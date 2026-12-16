"""Source-bounded lexical units and corpus-level counts (one row = one paper)."""

from __future__ import annotations

import re
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack, closing
from fnmatch import fnmatchcase
from pathlib import Path

import pandas as pd

from .term_variants import TERM_TOKEN


NGRAM_MODES = ("source_adjacent", "filtered_tokens")
QUERY_MODES = ("exact_phrase", "constituent_words", "wildcard", "off")
RANKINGS = ("term_frequency", "document_frequency")
_QUERY_WORD = re.compile(r"[a-z*?]+(?:-[a-z*?]+)*")
_FIELD = re.compile(r"\b(?:title-abs-key|title-abs|title|abs|key|authkey|indexterms|ts|ti|ab|ak|kp|all|tak)\s*(?=[(=])", re.I)
_CONTROL = re.compile(r"\[[^\]]+\]|\b(?:near|pre|w)\s*/\s*\d+", re.I)
_NON_TOPIC_SCOPE = re.compile(
    r"\b(?:limit-to|exclude|pubyear|doctype|affilcountry|srctitle|authlast|language|py|cu|la|dt)"
    r"\s*(?=[(=<>])", re.I,
)
_PUBMED_TOPIC_TAGS = {"tiab", "ti", "title", "title/abstract", "tw", "text word", "ot",
                      "other term", "mh", "majr", "mesh terms", "mesh major topic", "all fields"}
_SCHEMA = ["ngram", "count", "document_frequency", "prevalence_pct", "n_tokens"]
# Bound the pre-filter vocabulary; rare 3–4-grams can otherwise dwarf a corpus
# even when the final DF threshold retains very few of them.
_DF_BUFFER_TERMS = 150_000


def source_runs(text):
    """Consecutive original word tokens; any intervening non-space is a boundary."""
    end, words = 0, []
    for match in TERM_TOKEN.finditer(text.lower()):
        gap = text[end:match.start()]
        if words and (gap.strip() or "\n" in gap or "\r" in gap):
            yield words
            words = []
        words.append(match.group())
        end = match.end()
    if words:
        yield words


def query_patterns(query, mode):
    """Read quoted search phrases and unquoted terms, not field tags or Boolean syntax."""
    if mode not in QUERY_MODES:
        raise ValueError(f"Unknown query exclusion mode: {mode}")
    if mode == "off":
        return set()
    def extract(text):
        words = _QUERY_WORD.findall(text)
        if mode != "wildcard":
            words = [word.replace("*", "").replace("?", "") for word in words]
        return tuple(word for word in words if re.search("[a-z]", word))

    terms = set()
    query = (query or "").lower().translate(str.maketrans({"“": '"', "”": '"'}))
    for chunk in re.finditer(r'"([^"]*)"|\{([^}]*)\}|([^"{]+)', query):
        quoted = chunk[1] if chunk[1] is not None else chunk[2]
        if quoted is not None:
            words = extract(quoted)
            if words:
                terms.add(words)
        else:
            raw = chunk[3]
            if _NON_TOPIC_SCOPE.search(raw) or any(
                tag.strip() not in _PUBMED_TOPIC_TAGS for tag in re.findall(r"\[([^\]]+)\]", raw)
            ):
                raise ValueError("Paste the topical search terms only; remove date, language, author and other database filters.")
            loose = _FIELD.sub("", _CONTROL.sub(" ", raw))
            terms.update((word,) for word in extract(loose)
                         if word not in {"and", "or", "not", "near", "pre", "w"})
    if mode == "constituent_words":
        return {(word,) for phrase in terms for word in phrase}
    return terms


def phrase_words(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A lexical expression must contain words.")
    words = tuple(text.lower().split())
    if not all(TERM_TOKEN.fullmatch(word) for word in words):
        raise ValueError(f"Use words separated by spaces in lexical expressions: {text!r}.")
    return words


def normalize_thesaurus(values):
    """Compile literal, one-pass surface-form replacements (a blank target excludes)."""
    if values is not None and not isinstance(values, Mapping):
        raise ValueError("The thesaurus must map a source expression to a replacement or empty string.")
    rules = {}
    for source, target in (values or {}).items():
        if not isinstance(target, str):
            raise ValueError("Use an empty string to exclude a thesaurus entry.")
        key, value = phrase_words(source), phrase_words(target) if target.strip() else ()
        if key in rules and rules[key] != value:
            raise ValueError(f"Conflicting thesaurus entries for {' '.join(key)!r}.")
        rules[key] = value
    if set(rules).intersection(rules.values()):
        raise ValueError("Thesaurus chains, cycles and self-replacements are not supported.")
    return rules


class PhraseIndex:
    """Longest literal or wildcard phrase matching, anchored at the current token."""
    def __init__(self, expressions=()):
        index, wildcard = {}, []
        for tokens in sorted(set(expressions), key=lambda seq: (-len(seq), seq)):
            if "*" in tokens[0] or "?" in tokens[0]:
                wildcard.append(tokens)
            else:
                index.setdefault(tokens[0], []).append(tokens)
        self.index, self.wildcard = index, wildcard

    def match(self, words, i):
        best = ()
        for group in (self.index.get(words[i], ()), self.wildcard):
            for expr in group:
                if len(expr) <= len(best):
                    break
                if i + len(expr) <= len(words) and all(
                    term == words[i + j] or (
                        ("*" in term or "?" in term) and fnmatchcase(words[i + j], term)
                    )
                    for j, term in enumerate(expr)
                ):
                    best = expr
                    break
        return best

    def mask(self, words):
        # Union, not greedy selection: exclude "red giant" AND "giant star"
        # when both were specified and happen to overlap.
        blocked = set()
        if self.index or self.wildcard:
            for i in range(len(words)):
                found = self.match(words, i)
                if found:
                    blocked.update(range(i, i + len(found)))
        return blocked


def iter_ngrams(segments: str, min_n: int = 1, max_n: int = 4):
    """Enumerate overlapping normalized n-grams, never across stored run boundaries."""
    for segment in segments.splitlines():
        words = segment.split()
        for pos in range(len(words)):
            for n in range(min_n, min(max_n, len(words) - pos) + 1):
                yield " ".join(words[pos:pos+n])


def _admissible(term):
    parts = term.split()
    return len(parts) == len(set(parts)) and not (
        len(parts) > 1 and parts[-1] == "".join(word[0] for word in parts[:-1])
    )


def _retained_documents(documents, minimum, maximum):
    """Spill exact DF counts locally if the candidate vocabulary exceeds the buffer."""
    df = Counter()
    with ExitStack() as stack:
        db = None

        def flush():
            nonlocal db
            if db is None:
                root = stack.enter_context(tempfile.TemporaryDirectory(prefix="chronotome-lexical-"))
                db = stack.enter_context(closing(sqlite3.connect(str(Path(root) / "terms.sqlite"))))
                db.execute("CREATE TABLE counts (term TEXT PRIMARY KEY, papers INTEGER NOT NULL) WITHOUT ROWID")
            db.executemany("INSERT INTO counts VALUES (?, ?) ON CONFLICT(term) DO UPDATE "
                           "SET papers = papers + excluded.papers", df.items())
            db.commit()
            df.clear()

        for segments in documents:
            df.update(set(iter_ngrams(segments)))
            if len(df) >= _DF_BUFFER_TERMS:
                flush()
        if db is None:
            pairs = df.items()
        else:
            flush()
            pairs = db.execute("SELECT term, papers FROM counts WHERE papers BETWEEN ? AND ?", (minimum, maximum))
        return {term: value for term, value in pairs if minimum <= value <= maximum and _admissible(term)}


def frequency_table(documents, min_df, max_df, ranking, *, vocabulary_only=False):
    """Compute paper prevalence before TF; never allocate a paper × n-gram matrix."""
    n_docs = len(documents)
    retained = _retained_documents(documents, min_df, n_docs * max_df)
    if vocabulary_only:
        return tuple(sorted(retained))
    tf = Counter()
    for segments in documents:
        tf.update(term for term in iter_ngrams(segments) if term in retained)
    frame = pd.DataFrame.from_records(
        ((term, tf[term], value, 100. * value / n_docs, term.count(" ") + 1)
         for term, value in retained.items()), columns=_SCHEMA,
    )
    primary = "count" if ranking == "term_frequency" else "document_frequency"
    secondary = "document_frequency" if primary == "count" else "count"
    return frame.sort_values([primary, secondary, "ngram"],
                             ascending=[False, False, True], ignore_index=True)
