"""Find original evidence for a displayed term without fitting or re-tokenizing a model."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import re
from typing import Iterable, Mapping

import pandas as pd

from .lexical_stats import PhraseIndex
from .vocabulary import VOCABULARY_SOURCES


ORIGINAL_FIELDS = VOCABULARY_SOURCES
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[^\s])")
# WoS text may quote a word or part of a hyphenated token. Match the
# original offsets even when the analytical spelling omits those quotes.
_ORIGINAL_WORD = re.compile(r'\b[a-z]+(?:"?-"?[a-z]+)*\b', re.IGNORECASE)
_WORD_GAP = re.compile(r'(?:"?[^\S\r\n]+"?|[^\S\r\n]+"[^\S\r\n]+)')


def context_pattern(
    term: str, term_merges: Mapping[str, str] | None = None,
    surface_forms: Mapping[str, Iterable[str]] | None = None,
    phrase_aliases: Mapping[str, Iterable[str]] | None = None,
) -> re.Pattern:
    """Match a displayed phrase and attested original forms of each emitted token."""
    phrase = _context_expression(term, term_merges, surface_forms, phrase_aliases)
    return re.compile(r"(?<![\w-])" + phrase + r"(?![\w-])", re.IGNORECASE)


def _context_expression(term, term_merges, surface_forms, phrase_aliases):
    words = term.casefold().split()
    if not words:
        raise ValueError("Select a word or phrase to inspect.")
    forms = {word: {word} for word in words}
    for word in forms:
        forms[word].update((surface_forms or {}).get(word, ()))
    for plural, singular in (term_merges or {}).items():
        if singular.casefold() in forms:
            forms[singular.casefold()].add(plural.casefold())

    def literal(word):
        return r'"?-"?'.join(re.escape(part) for part in word.split("-"))

    parts = ["(?:" + "|".join(literal(form) for form in sorted(forms[word])) + ")" for word in words]
    phrase = _WORD_GAP.pattern.join(parts)
    if phrase_aliases:
        def originals(label):
            return [_WORD_GAP.pattern.join(map(literal, a.split())) for a in phrase_aliases.get(label, ()) if a.strip()]

        # Also recognize a complete source alias inside a longer n-gram (e.g. "CNN classifier").
        # Long intact keywords are not decomposed into all their possible subphrases.
        if len(words) <= 4:
            suffix = {len(words): ""}
            for i in reversed(range(len(words))):
                choices = [parts[i] + suffix[i + 1]]
                for j in range(i + 1, len(words) + 1):
                    choices.extend(a + suffix[j] for a in originals(" ".join(words[i:j])))
                suffix[i] = (_WORD_GAP.pattern if i else "") + "(?:" + "|".join(choices) + ")"
            phrase = suffix[0]
        else:
            phrase = "(?:" + "|".join([phrase, *originals(" ".join(words))]) + ")"
    return phrase


class ConceptPattern:
    """Keep only original matches that occupy a complete concept on the map.

    The saved segments decide paper membership. Within an eligible paper, replay
    phrase selection over the original spelling so that a separate mention of
    'intelligence' does not highlight the one inside 'artificial intelligence'.
    """

    def __init__(self, label, index, term_merges=None, surface_forms=None, phrase_aliases=None):
        self.label = label
        self.index = index
        self.normalized = index.normalized(label)
        forms = surface_forms or {}
        self.lemmas = {raw: word for word, variants in forms.items() for raw in variants}
        self.lemmas.update(term_merges or {})
        self.replacements = {
            tuple(raw.split()): term.split() for term, variants in (phrase_aliases or {}).items()
            for raw in variants if raw.strip()
        }
        self.aliases = PhraseIndex(self.replacements)
        # _spans enforces whole source tokens. A standalone dash can precede
        # a mention, whereas a compound like "non-artificial" stays intact.
        expression = _context_expression(self.normalized, term_merges, forms, phrase_aliases)
        self.literal = re.compile(r"\b" + expression + r"\b", re.IGNORECASE)

    def contributes(self, segments):
        return (isinstance(segments, str) and self.normalized in segments
                and self.label in self.index.terms(segments))

    def _spans(self, run):
        words = [match.group().lower().replace('"', '') for match in run]
        normalized, offsets = [], []
        i = 0
        while i < len(words):
            source = self.aliases.match(words, i)
            end = i + (len(source) or 1)
            tokens = self.replacements[source] if source else [self.lemmas.get(words[i], words[i])]
            normalized.extend(tokens)
            offsets.extend([(run[i].start(), run[end - 1].end())] * len(tokens))
            i = end
        for start, stop, label in self.index.spans(normalized):
            if label == self.label:
                yield offsets[start][0], offsets[stop - 1][1]

    @staticmethod
    def _runs(text):
        run = []
        for token in _ORIGINAL_WORD.finditer(text):
            if run:
                gap = text[run[-1].end():token.start()]
                if not _WORD_GAP.fullmatch(gap):
                    yield run
                    run = []
            run.append(token)
        if run:
            yield run

    def finditer(self, text):
        candidates = {match.span(): match for match in self.literal.finditer(text)}
        if candidates:
            for run in self._runs(text):
                for span in self._spans(run):
                    if span in candidates:
                        yield candidates[span]

    def search(self, text):
        return next(self.finditer(text), None)


def _raw_parts(value, field):
    if field in ORIGINAL_FIELDS[:2]:
        if isinstance(value, str) and value.strip():
            yield value
        return
    for item in value if isinstance(value, (tuple, list)) else (value,):
        if isinstance(item, str):
            yield from (part for part in re.split(r"[;\n]+", item) if part.strip())


def _first_match(field, value, pattern):
    for part in _raw_parts(value, field):
        if not pattern.search(part):
            continue
        if field == "Abstract":
            # Never manufacture a sentence by joining source fields or removing words.
            for sentence in _SENTENCES.split(part):
                if pattern.search(sentence):
                    return sentence.strip()
        else:
            return part.strip()
    return None


@dataclass
class ContextMatches:
    """Only integer row positions are retained, even for very frequent terms."""
    sentences: array
    keywords_only: array


def find_term_context(
    data: pd.DataFrame, pattern: re.Pattern | ConceptPattern, *, source_fields: Iterable[str] | None = None,
    processed_term: str | None = None, exact_keyword: bool = False,
) -> ContextMatches:
    """Partition matching papers into disjoint text and keyword-only groups.

    For a map made from a single raw field, restrict eligible papers to those matching
    that field, then still return the paper's original prose when available.
    """
    scope = set(ORIGINAL_FIELDS if source_fields is None else source_fields)
    if not scope <= set(ORIGINAL_FIELDS):
        raise ValueError("Term context must use original thematic fields.")
    if exact_keyword and not scope <= set(ORIGINAL_FIELDS[2:]):
        raise ValueError("Whole-keyword context needs a keyword field selection.")
    columns = {field: data[field].array for field in ORIGINAL_FIELDS if field in data}
    concept_rows = None
    if isinstance(pattern, ConceptPattern):
        if exact_keyword or "Lexical_Segments" not in data:
            raise ValueError("Concept evidence requires the segmented text used to build the map.")
        concept_rows = data["Lexical_Segments"].array
        processed_term = None
    cleaned = data["Processed_Text"].array if processed_term is not None else None
    segments = data["Lexical_Segments"].array if cleaned is not None and "Lexical_Segments" in data else None
    displayed = context_pattern(processed_term) if processed_term is not None else None
    found = ContextMatches(array("I"), array("I"))
    for i in range(len(data)):
        if concept_rows is not None and not pattern.contributes(concept_rows[i]):
            continue
        if cleaned is not None and (not isinstance(cleaned[i], str) or not displayed.search(cleaned[i])):
            continue
        if segments is not None and not any(displayed.search(run) for run in segments[i].splitlines()):
            continue
        text_match = False
        eligible = False
        for field, column in columns.items():
            if field not in scope and field not in ORIGINAL_FIELDS[:2]:
                continue
            if exact_keyword and field in scope:
                matched = any(pattern.fullmatch(entry.strip()) for entry in _raw_parts(column[i], field))
            else:
                matched = _first_match(field, column[i], pattern) is not None
            if matched:
                text_match |= field in ORIGINAL_FIELDS[:2]
                eligible |= field in scope
                if eligible and text_match:
                    break
        if eligible:
            (found.sentences if text_match else found.keywords_only).append(i)
    return found


def original_excerpts(row: pd.Series, pattern: re.Pattern | ConceptPattern, *, keywords_only: bool,
                      exact_keyword=False, source_fields=None):
    """Return one verbatim excerpt per matching field from a single paper."""
    fields = ORIGINAL_FIELDS[2:] if keywords_only else ORIGINAL_FIELDS[:2]
    if keywords_only and exact_keyword:
        return {field: excerpt for field in fields if not source_fields or field in source_fields
                if (excerpt := next((entry.strip() for entry in _raw_parts(row.get(field), field)
                                     if pattern.fullmatch(entry.strip())), None))}
    return {
        field: excerpt for field in fields
        if (excerpt := _first_match(field, row.get(field), pattern)) is not None
    }
