"""Find cross-database pairs for human review after automatic deduplication."""

import re
from collections import Counter, defaultdict

import pandas as pd


_COLUMNS = ["Left ID", "Right ID", "Abstract overlap"]
_MIN_WORDS = 20
_MAX_PAIRS = 10_000


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def _overlaps(terms, prefix, postings):
    """Test each candidate once, ruling out impossible lengths before intersection."""
    seen = set()
    for token in prefix:
        for uid, other in postings.get(token, ()):
            if uid in seen:
                continue
            seen.add(uid)
            if 5 * min(len(terms), len(other)) < 4 * max(len(terms), len(other)):
                continue
            if terms == other:
                yield uid, 1.0
                continue
            common = len(terms & other)
            union = len(terms) + len(other) - common
            if 5 * common >= 4 * union:
                yield uid, common / union


def find_duplicate_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare single-source publications from different databases; never merge.

    A pair qualifies at Jaccard >= 4/5. Each abstract can therefore have at
    most floor(n/5) unshared words. In a common rarest-first order, the first
    shared word must be in both prefixes of length floor(n/5) + 1. Indexing
    just these prefixes avoids building a dense paper-by-paper matrix.
    """
    empty = pd.DataFrame(columns=_COLUMNS)
    if frame.empty or "Abstract" not in frame:
        return empty
    ids = frame["Chronotome_ID"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("Duplicate review requires unique publication IDs.")

    sources = defaultdict(list)
    for uid, databases, text in zip(ids, frame["Databases"], frame["Abstract"]):
        if len(databases) == 1 and isinstance(text, str) and text:
            sources[databases[0]].append((uid, text))
    if len(sources) < 2:
        return empty

    frequencies = Counter()
    for papers in sources.values():
        for _, text in papers:
            frequencies.update(_words(text))
    # Integer token IDs let all postings share the same vocabulary.
    ranks = {word: i for i, word in enumerate(sorted(frequencies, key=frequencies.get))}
    del frequencies

    matches = []
    indexes = {}
    # Compare against previous databases only. The largest needs no index.
    order = sorted(sources, key=lambda source: len(sources[source]))
    for source in order:
        index = defaultdict(list)
        for uid, text in sources[source]:
            terms = {ranks[word] for word in _words(text)}
            if len(terms) < _MIN_WORDS:
                continue
            prefix = sorted(terms)[:len(terms) // 5 + 1]
            for previous, postings in indexes.items():
                for other_uid, overlap in _overlaps(terms, prefix, postings):
                    if len(matches) >= _MAX_PAIRS:
                        empty.attrs["warning"] = (
                            f"More than {_MAX_PAIRS:,} potential duplicate pairs. Review was skipped "
                            "and no manual merges were made. Try a smaller collection."
                        )
                        return empty
                    left, right = (uid, other_uid) if source < previous else (other_uid, uid)
                    matches.append((left, right, overlap))
            if source != order[-1]:
                record = (uid, terms)
                for token in prefix:
                    index[token].append(record)
        indexes[source] = index

    matches.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))
    return pd.DataFrame(matches, columns=_COLUMNS)
