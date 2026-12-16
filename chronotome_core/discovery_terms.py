"""Document-presence units shared by time-based discovery reports."""

from collections import Counter
from heapq import nsmallest
from numbers import Integral

import numpy as np

from .lexical_stats import iter_ngrams, source_runs
from .map_term_sources import KEYWORD_FIELDS, keyword_entries
from .network_periods import publication_year
from .preprocessing import select_author_text


ENTITY_FIELDS = {
    "terms": ("Lexical_Segments", "Processed_Text", "Title", "Abstract"),
    "concepts": ("Lexical_Segments",),
    "keywords": KEYWORD_FIELDS["combined_keywords"],
    "authors": ("Author Full Names", "Authors"),
    "institutions": ("Institutions_Extracted",),
    "countries": ("Countries_Extracted",),
    "journals": ("Source Title",),
    "lda": ("Dominant_Topic",),
    "nmf": ("NMF_Dominant_Topic",),
}
VOCABULARY_ENTITIES = ("terms", "concepts", "keywords")
_MISSING = {"", "unknown", "nan", "none", "<na>", "n/a", "missing/incomplete institution data"}


def dated_years(data):
    """Return positionally aligned years; undated papers never enter annual denominators."""
    if "Publication Year" not in data:
        raise ValueError("This report requires publication years.")
    return np.fromiter((publication_year(v) or 0 for v in data["Publication Year"].array),
                       dtype=np.int16, count=len(data))


def entity_fields(data, entity):
    """Prefer the selected, cleaned vocabulary over any raw text columns."""
    if entity not in ENTITY_FIELDS:
        raise ValueError("Select one of: " + ", ".join(ENTITY_FIELDS))
    fields = [col for col in ENTITY_FIELDS[entity] if col in data]
    if not fields:
        raise ValueError("This analysis requires " + " or ".join(ENTITY_FIELDS[entity]) + ".")
    if entity == "terms" and fields[0] in ("Lexical_Segments", "Processed_Text"):
        return fields[:1]
    return fields


def report_ngram(entity, ngram):
    """Choose an exact length for lexical terms or a maximum length for concepts."""
    if ngram is None:
        return 3 if entity == "concepts" else 1
    if isinstance(ngram, bool) or not isinstance(ngram, Integral) or not 1 <= ngram <= 4:
        raise ValueError("Choose a phrase length from 1 to 4.")
    if entity == "concepts" and ngram < 2:
        raise ValueError("Choose a maximum concept length from 2 to 4 words.")
    return int(ngram)


def entity_metadata(data, entity, ngram, read):
    settings = {"entity": entity, "fields": entity_fields(data, entity), "ngram": ngram}
    if entity == "concepts":
        settings.update(read.metadata)
        settings["ngram_range"] = (1, ngram)
        settings["concept_vocabulary"] = "One vocabulary across all included years"
    return settings


def entity_reader(data, entity, ngram, *, positions, min_documents):
    """Return a restartable per-row reader. Repetitions in a single paper count once."""
    if not isinstance(min_documents, Integral) or isinstance(min_documents, bool) or min_documents < 1:
        raise ValueError("Minimum papers must be a positive integer.")
    fields = [data[col].array for col in entity_fields(data, entity)]
    if entity == "concepts":
        from .concepts import discovery_concept_reader

        return discovery_concept_reader(
            data, max_words=ngram, min_documents=min_documents, positions=positions,
        )
    if entity == "keywords":
        return lambda i: set(keyword_entries(col[i] for col in fields))
    if entity == "terms" and "Lexical_Segments" not in data and "Processed_Text" not in data:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        def raw_terms(i):
            units = set()
            for col in fields:
                if isinstance(col[i], str):
                    for words in source_runs(col[i]):
                        for start in range(len(words) - ngram + 1):
                            phrase = words[start:start + ngram]
                            if ENGLISH_STOP_WORDS.isdisjoint(phrase):
                                units.add(" ".join(phrase))
            return units

        return raw_terms
    values = select_author_text(data).array if entity == "authors" else fields[0]

    def read(i):
        value = values[i]
        if entity == "terms":
            # Use stored segment boundaries in preference to the flattened model text.
            if not isinstance(value, str):
                return set()
            return set(iter_ngrams(value.casefold(), ngram, ngram))
        if entity in ("lda", "nmf"):
            topic = publication_year(value)
            return {f"{entity.upper()} topic {topic}"} if topic else set()
        if entity == "authors" and isinstance(value, str):
            value = value.split(";")
        entries = value if isinstance(value, (tuple, list, set)) else (value,)
        return {v.strip() for v in entries if isinstance(v, str) and v.strip().casefold() not in _MISSING}

    return read


def ranked_entities(read, positions, minimum, limit):
    """Count first, then build matrices only for the selected vocabulary."""
    if not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 1:
        raise ValueError("Entity limit must be a positive integer.")
    counts = Counter()
    for i in positions:
        counts.update(read(i))
        if len(counts) > 500_000:
            raise ValueError("More than 500,000 distinct entries. Try shorter phrases or narrower periods.")
    eligible = (term for term, n in counts.items() if n >= minimum)
    top = nsmallest(limit, eligible, key=lambda term: (-counts[term], term))
    return {term: counts[term] for term in top}, sum(n >= minimum for n in counts.values())
