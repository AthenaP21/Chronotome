"""Units of observation for text-term and whole-keyword co-occurrence."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import re
import unicodedata


TERM_SOURCE_LABELS = {
    "concepts": "Concept-aware mapping",
    "lexical": "Overlapping thematic n-grams",
    "author_keywords": "Author keywords (whole entries)",
    "indexed_keywords": "Indexed keywords (whole entries)",
    "combined_keywords": "Author and indexed keywords (whole entries)",
    "noun_phrases": "English noun phrases in titles and abstracts",
    "raw_text": "N-grams from a single text field",
}
KEYWORD_FIELDS = {
    "author_keywords": ("Author Keywords",),
    "indexed_keywords": ("Keywords Plus", "Scopus Indexed Keywords"),
    "combined_keywords": ("Author Keywords", "Keywords Plus", "Scopus Indexed Keywords"),
}
SINGLE_TEXT_FIELDS = ("Processed_Text", "Title", "Abstract", *KEYWORD_FIELDS["combined_keywords"])
_MISSING = {"", "na", "n/a", "nan", "<na>", "null", "none"}
_WORD_OR_PUNCT = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*|[^\s]", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
_RAW_BOUNDARY = re.compile(r"[.!?;\r\n]+")


def canonical_label(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def resolve_map_thesaurus(value):
    """Validate a one-pass, whole-label map; an empty replacement excludes a term."""
    if not isinstance(value, Mapping):
        raise ValueError("term_thesaurus must map whole labels to replacements (empty means exclude).")
    result = {}
    for source, target in value.items():
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError("Thesaurus labels and replacements must be text.")
        source, target = canonical_label(source), canonical_label(target)
        if not source or (source in result and result[source] != target):
            raise ValueError("Thesaurus rules must have unique, nonempty source labels.")
        result[source] = target
    if set(result).intersection(result.values()):
        raise ValueError("Thesaurus chains, cycles and self-replacements are not supported.")
    return result


def raw_field_fragments(field):
    """Keep obvious sentence and keyword boundaries when inspecting a raw field."""
    for value in field if isinstance(field, (list, tuple)) else (field,):
        if isinstance(value, str):
            yield from (part for part in _RAW_BOUNDARY.split(value) if part.strip())


def keyword_entries(fields):
    """Read semicolon/newline-separated provider entries; a comma is part of a label."""
    for value in fields:
        for part in value if isinstance(value, (tuple, list)) else (value,):
            if isinstance(part, str):
                for entry in re.split(r"[;\r\n]+", part):
                    term = canonical_label(entry)
                    if term not in _MISSING:
                        yield term


@lru_cache(maxsize=4096)
def _verb_only_inflection(word):
    """Disambiguate a plural tag only if WordNet knows a verb but no noun."""
    from nltk.corpus import wordnet
    return bool(wordnet.morphy(word, wordnet.VERB)) and not wordnet.morphy(word, wordnet.NOUN)


def _noun_runs(tagged):
    """Maximal adjective* noun+ spans; dropped tokens and punctuation are boundaries."""
    words = []
    has_noun = False
    for word, tag in tagged:
        is_word = any(c.isalpha() for c in word)
        if has_noun and tag == "NNS" and word.lower().endswith("s") and _verb_only_inflection(word.lower()):
            tag = "VBZ"
        if tag.startswith("NN") and is_word:
            words.append(word)
            has_noun = True
        elif tag.startswith("JJ") and is_word and not has_noun:
            words.append(word)
        else:
            if has_noun:
                yield canonical_label(" ".join(words))
            words = [word] if tag.startswith("JJ") and is_word else []
            has_noun = False
    if has_noun:
        yield canonical_label(" ".join(words))


def noun_phrases(fields):
    """Extract English phrases, never across title, abstract, or sentence boundaries."""
    try:
        from nltk import pos_tag
        for field in fields:
            if not isinstance(field, str):
                continue
            for sentence in _SENTENCE.split(field):
                tokens = _WORD_OR_PUNCT.findall(sentence)
                if tokens:
                    yield from _noun_runs(pos_tag(tokens))
    except (ImportError, LookupError) as exc:
        raise ValueError(
            "English noun phrases need NLTK, its English POS tagger, and WordNet. "
            "Install the language resources on Thematic Analysis, or select a lexical or keyword map."
        ) from exc


def document_source(data, source, settings, lexical_vocabulary):
    """Return a restartable stream of document terms and the original source fields."""
    if source == "lexical":
        from .lexical_stats import iter_ngrams
        if "Lexical_Segments" not in data or lexical_vocabulary is None:
            raise ValueError("Retained thematic n-grams require Lexical_Segments and the retained thematic vocabulary.")
        if isinstance(lexical_vocabulary, (str, bytes)):
            raise ValueError("lexical_vocabulary must be a collection of n-gram labels, not one string.")
        lo, hi = settings["ngram_range"]
        allowed = {term for term in lexical_vocabulary if isinstance(term, str) and lo <= len(term.split()) <= hi}
        if not allowed:
            raise ValueError("No retained thematic terms have the selected n-gram length.")
        def lexical_documents():
            for runs in data["Lexical_Segments"].array:
                yield ((term for term in iter_ngrams(runs, lo, hi) if term in allowed)
                       if isinstance(runs, str) else ())
        return lexical_documents, ("Lexical_Segments",)
    noun_mode = source == "noun_phrases"
    expected = ("Title", "Abstract") if noun_mode else KEYWORD_FIELDS[source]
    fields = tuple(field for field in expected if field in data)
    if not fields:
        raise ValueError("This map requires " + " or ".join(expected) + ".")
    extractor = noun_phrases if noun_mode else keyword_entries
    rules = settings["term_thesaurus"]
    def documents():
        for row in zip(*(data[field].array for field in fields)):
            yield (replacement for term in extractor(row) if (replacement := rules.get(term, term)))
    return documents, fields
