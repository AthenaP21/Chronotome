"""Paper evidence and annual link counts for the generated global institutional map."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import pandas as pd

from .institutional_bibliometrics import _clean_institution, _network_papers
from .network_periods import check_period, count_years, evidence_frame, in_period, publication_year


def _papers(result):
    frame = result["data"]  # Already filtered by Global_All, Global_MCP or Global_SCP.
    years = frame["Publication Year"].array if "Publication Year" in frame else None
    cap = result["metadata"]["max_institutions_per_paper"]
    for pos, names in enumerate(_network_papers(frame, cap)):
        yield pos, publication_year(years[pos]) if years is not None else None, names or ()


def institutional_edge_history(result: dict, edges: Iterable[tuple[str, str]]) -> dict:
    """Count links by year; the denominator includes *all* papers in the chosen global scope."""
    papers = ((year, names) for _, year, names in _papers(result))
    return count_years(result["full_graph"], edges, papers)


def _address_entries(affiliations, prepared, ids, source, target):
    """Look up selected endpoints by an explicit, unambiguous entity-resolution article ID."""
    entries = defaultdict(set)
    if (
        not ids or affiliations is None or "Article_Index" not in prepared
        or not {"Article_Index", "Institution_Extracted", "Affiliations_Cleaned"} <= set(affiliations)
    ):
        return entries
    # Duplicate IDs in an imported handoff cannot reliably identify a paper, even
    # if one of its duplicate rows was removed by the current publication filter.
    keys = prepared["Article_Index"]
    valid = ids.difference(keys[keys.duplicated(keep=False)].dropna())
    paper_ids = affiliations["Article_Index"]
    institutions = affiliations["Institution_Extracted"].array
    addresses = affiliations["Affiliations_Cleaned"].array
    for pos in paper_ids.isin(valid).to_numpy().nonzero()[0]:
        node, address = _clean_institution(institutions[pos]), addresses[pos]
        if node in (source, target) and isinstance(address, str) and address.strip():
            entries[paper_ids.iat[pos], node].add(address.strip())
    return entries


def institutional_edge_evidence(
    affiliations: pd.DataFrame | None, result: dict, source: str, target: str, *, period=None,
) -> pd.DataFrame:
    """One row per shared paper; missing addresses are not inferred from names or row positions."""
    check_period(period)
    if not result["full_graph"].has_edge(source, target):
        raise ValueError("Select a link from the generated institutional network.")
    frame = result["data"]
    article_ids, titles, dois = (
        frame[col].array if col in frame else None for col in ("Article_Index", "Title", "DOI")
    )
    matched = []
    for pos, year, names in _papers(result):
        if not in_period(year, period) or source not in names or target not in names:
            continue
        matched.append((
            article_ids[pos] if article_ids is not None else pd.NA,
            titles[pos] if titles is not None else pd.NA,
            year,
            dois[pos] if dois is not None else pd.NA,
        ))
    ids = {article for article, *_ in matched if pd.notna(article)}
    entries = _address_entries(affiliations, result["prepared_data"], ids, source, target)
    return evidence_frame((
        (*row, *("\n".join(sorted(entries.get((row[0], node), ()))) or pd.NA for node in (source, target)))
        for row in matched
    ))
