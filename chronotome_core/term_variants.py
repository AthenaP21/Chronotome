"""Corpus-attested candidates for reviewable singular/plural normalization."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping

import pandas as pd

from .vocabulary import VOCABULARY_SOURCES

TERM_TOKEN = re.compile(r"\b[a-z]+(?:-[a-z]+)*\b")
PROTECTED_TERMS = frozenset({
    "species", "subspecies", "series", "dynamics", "physics", "mathematics",
    "mechanics", "statistics", "optics", "economics", "ethics", "linguistics",
    "news", "data", "means", "headquarters", "sheep", "deer", "fish", "lens", "bias",
    "axes", "bases",  # Ambiguous singulars.
})
_IRREGULAR_SINGULARS = {
    "analyses": "analysis",
    "appendices": "appendix",
    "biases": "bias",
    "criteria": "criterion",
    "crises": "crisis",
    "diagnoses": "diagnosis",
    "hypotheses": "hypothesis",
    "indices": "index",
    "lenses": "lens",
    "matrices": "matrix",
    "phenomena": "phenomenon",
    "syntheses": "synthesis",
    "theses": "thesis",
    "vertices": "vertex",
}
_PAIR_COLUMNS = ["Plural", "Singular", "Plural occurrences", "Singular occurrences"]


def is_protected_term(term: str) -> bool:
    return term.rsplit("-", 1)[-1] in PROTECTED_TERMS


def _possible_singulars(plural: str) -> set[str]:
    prefix, sep, word = plural.rpartition("-")
    if is_protected_term(plural):
        return set()
    if word in _IRREGULAR_SINGULARS:
        return {prefix + sep + _IRREGULAR_SINGULARS[word]}
    if not word.endswith("s") or word.endswith(("ss", "us", "is", "ics")):
        return set()
    candidates = {word[:-1]}
    if word.endswith("ies"):
        candidates.add(word[:-3] + "y")
    if word.endswith(("ches", "shes", "sses", "xes", "zes", "oes")):
        candidates.add(word[:-2])
    return {prefix + sep + candidate for candidate in candidates if len(candidate) >= 3}


def thematic_field_text(value: object) -> str:
    """Read text or list-valued keyword fields without tokenizing Python list syntax."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(entry for entry in value if isinstance(entry, str))
    return ""


def suggest_term_variants(data: pd.DataFrame) -> pd.DataFrame:
    """Count raw text occurrences and suggest pairs only when both forms occur.

    These are spelling-based candidates, not declarations that the two terms
    mean the same thing. Skip competing singulars and chained mappings.
    """
    counts: Counter[str] = Counter()
    for column in VOCABULARY_SOURCES:
        if column in data:
            for value in data[column]:
                text = thematic_field_text(value)
                if text:
                    counts.update(TERM_TOKEN.findall(text.lower()))

    pairs = []
    for plural, plural_count in counts.items():
        candidates = [word for word in _possible_singulars(plural) if word in counts]
        if len(candidates) == 1:
            singular = candidates[0]
            pairs.append((plural, singular, plural_count, counts[singular]))
    plurals = {pair[0] for pair in pairs}
    competing = plurals.intersection(pair[1] for pair in pairs)
    pairs = [pair for pair in pairs if pair[0] not in competing and pair[1] not in competing]
    pairs.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))
    return pd.DataFrame(pairs, columns=_PAIR_COLUMNS)


def normalize_term_merges(merges: Mapping[str, str] | None) -> dict[str, str]:
    """Validate explicit one-token mappings, including hyphenated terms."""
    if merges is None:
        return {}
    if not isinstance(merges, Mapping):
        raise ValueError("Term merges must map each plural to its singular.")
    normalized: dict[str, str] = {}
    for raw_plural, raw_singular in merges.items():
        if not isinstance(raw_plural, str) or not isinstance(raw_singular, str):
            raise ValueError("Each term merge must use text for both forms.")
        plural, singular = raw_plural.strip().lower(), raw_singular.strip().lower()
        if not TERM_TOKEN.fullmatch(plural) or not TERM_TOKEN.fullmatch(singular) or plural == singular:
            raise ValueError(f"Use two different single words for a term merge: {raw_plural!r}, {raw_singular!r}.")
        if plural in normalized and normalized[plural] != singular:
            raise ValueError(f"Choose only one singular form for {plural!r}.")
        normalized[plural] = singular
    if normalized.keys() & normalized.values():
        raise ValueError("A singular form cannot also be the plural in another term merge.")
    return dict(sorted(normalized.items()))
