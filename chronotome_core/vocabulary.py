"""Select thematic inputs without changing the bibliographic record."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

import pandas as pd


# Keep the traditional text order, with the two indexed fields now distinct.
DEFAULT_SOURCES = ("Keywords Plus", "Scopus Indexed Keywords", "Author Keywords", "Abstract", "Title")
VOCABULARY_SOURCES = (
    "Title", "Abstract", "Author Keywords", "Keywords Plus", "Scopus Indexed Keywords",
    "MeSH", "Other Keywords", "OpenAlex Keywords", "OpenAlex Topics", "Primary OpenAlex Topic",
    "Fields of Research", "SDGs",
)


def normalize_vocabulary_sources(sources) -> tuple[str, ...] | None:
    """None selects the standard vocabulary; an empty selection is not a default."""
    if sources is None:
        return None
    if not isinstance(sources, (list, tuple)) or not sources:
        raise ValueError("Choose at least one thematic vocabulary source as a list or tuple.")
    for source in sources:
        if not isinstance(source, str) or source not in VOCABULARY_SOURCES:
            raise ValueError(f"Unknown thematic vocabulary source: {source!r}")
    return tuple(dict.fromkeys(sources))


def _tables(linked_tables):
    for name in ("keywords", "classifications"):
        table = (linked_tables or {}).get(name)
        if table is not None and not table.empty:
            if not {"Chronotome_ID", "Vocabulary", "Term"}.issubset(table):
                raise ValueError(f"The {name} table needs Chronotome_ID, Vocabulary and Term.")
            yield table


def quoted_prose_sources(linked_tables):
    """Identify quoted title/abstract values by publication, not by upload order.

    A fused paper can get its abstract from another database. If the identical
    value occurs in multiple sources, leave the primary database in charge.
    """
    records = (linked_tables or {}).get("source_metadata")
    provenance = (linked_tables or {}).get("provenance")
    if records is None or provenance is None:
        return {}
    databases = dict(zip(provenance["File ID"], provenance["Database"]))
    origins = {}
    for field in ("Title", "Abstract"):
        if field not in records:
            continue
        for uid, file_id, text in zip(records["Chronotome_ID"], records["File ID"], records[field]):
            if isinstance(text, str) and '"' in text:
                key = (uid, field, text)
                source = databases.get(file_id)
                if origins.setdefault(key, source) != source:
                    origins[key] = None
    return origins


def _has_text(series):
    for cell in series.array:
        if isinstance(cell, str) and cell.strip():
            return True
        if isinstance(cell, (list, tuple)) and any(isinstance(v, str) and v.strip() for v in cell):
            return True
    return False


def available_vocabulary_sources(data, linked_tables=None) -> tuple[str, ...]:
    """Offer sources present in this corpus, including linked classifications."""
    available = {name for name in DEFAULT_SOURCES if name in data and _has_text(data[name])}
    if "Chronotome_ID" in data:
        for table in _tables(linked_tables):
            available.update(name for name in table["Vocabulary"].unique()
                             if isinstance(name, str) and (name not in DEFAULT_SOURCES or name not in data))
    return tuple(name for name in VOCABULARY_SOURCES if name in available)


def vocabulary_frame(
    data: pd.DataFrame,
    linked_tables: Mapping[str, pd.DataFrame] | None = None,
    sources=None,
) -> pd.DataFrame:
    """Align the selected text to the corpus, preserving each paper and each term boundary.

    Reviewed author and indexed fields take precedence over their raw linked rows,
    even when cleaning removed every term. Linked terms are never joined by row
    position. Papers with no selected terms stay in the document denominator.
    """
    selected = normalize_vocabulary_sources(sources) or DEFAULT_SOURCES
    if data is None or data.empty:
        raise ValueError("The thematic-analysis dataset is empty.")
    columns = {name: data[name] for name in selected if name in DEFAULT_SOURCES and name in data}
    needed = set(selected).difference(columns)
    if needed and "Chronotome_ID" in data:
        by_source = defaultdict(dict)
        for table in _tables(linked_tables):
            # Read the columns directly: the linked tables can be many times
            # larger than the paper table, so don't materialize a filtered copy.
            rows = zip(table["Chronotome_ID"].array, table["Vocabulary"].array, table["Term"].array)
            for paper, source, term in rows:
                if source in needed and pd.notna(paper) and isinstance(term, str) and term.strip():
                    by_source[source].setdefault(paper, []).append(term.strip())
        # A primary OpenAlex topic is also a member of its full topic list.
        if "Primary OpenAlex Topic" in by_source and "OpenAlex Topics" in by_source:
            for paper, primary in by_source["Primary OpenAlex Topic"].items():
                topics = by_source["OpenAlex Topics"].get(paper)
                if topics:
                    skip = {value.casefold() for value in primary}
                    topics[:] = [term for term in topics if term.casefold() not in skip]
        while by_source:
            source, terms = by_source.popitem()
            for paper, values in terms.items():
                terms[paper] = tuple(dict.fromkeys(values))
            columns[source] = data["Chronotome_ID"].map(terms)
    if not columns or (sources is not None and not any(_has_text(col) for col in columns.values())):
        raise ValueError("No text was found for the selected vocabulary sources. Choose another source.")
    return pd.DataFrame({name: columns[name] for name in selected if name in columns},
                        index=data.index, copy=False)
