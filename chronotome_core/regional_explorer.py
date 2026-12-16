"""Paper evidence and year counts for links in one generated regional network."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .regional_bibliometrics import _country, _scoped_articles, _text
from .network_periods import check_period, count_years, evidence_frame, in_period, publication_year


def _year_column(affiliations):
    return affiliations["Publication Year"].array if "Publication Year" in affiliations else None


def _publication_year(years, positions):
    if years is None:
        return None
    # Resolved addresses normally repeat the same year. Never attribute ambiguous
    # or undated papers to a period just because one address happens to come first.
    year = None
    for position in positions:
        candidate = publication_year(years[position])
        if candidate is not None:
            if year is not None and year != candidate:
                return None
            year = candidate
    return year


def _papers(affiliations, result):
    settings = result["metadata"]
    return _scoped_articles(
        affiliations, set(settings["countries"]), settings["publication_type"],
        result["_article_country_counts"], settings["max_institutions_per_paper"],
    )


def regional_edge_history(
    affiliations: pd.DataFrame, result: dict, edges: Iterable[tuple[str, str]],
) -> dict:
    """Count visible links by year without retaining publication IDs per link.

    The denominator is the number of scoped regional publications, including
    single-institution and oversized papers, as in the full regional overview.
    The None bucket retains papers that cannot be assigned to a year.
    """
    years = _year_column(affiliations)
    papers = (
        (_publication_year(years, paper.positions), () if paper.oversized else paper.locations)
        for paper in _papers(affiliations, result) if paper.regional
    )
    return count_years(result["graph"], edges, papers, locations=result["_node_locations"])


def regional_edge_evidence(
    affiliations: pd.DataFrame, result: dict, source: str, target: str, *, period=None,
) -> pd.DataFrame:
    """Return one row per supporting paper and the two sets of actual resolved address entries.

    Source and target follow the supplied order, including for distinct locations
    with the same institution name. An unavailable address stays missing rather
    than substituting an institution label or a joint-affiliation credit.
    """
    check_period(period)
    if not result["graph"].has_edge(source, target):
        raise ValueError("Select a link from the generated regional network.")
    locations = result["_node_locations"]
    endpoints = (locations[source], locations[target])
    years = _year_column(affiliations)
    names = affiliations["Institution_Extracted"].array
    countries = affiliations["Country_Standardized"].array
    addresses = affiliations["Affiliations_Cleaned"].array if "Affiliations_Cleaned" in affiliations else None
    title_doi = [affiliations[col].array if col in affiliations else None for col in ("Title", "DOI")]
    rows = []
    for paper in _papers(affiliations, result):
        if not paper.regional or paper.oversized or not all(node in paper.locations for node in endpoints):
            continue
        year = _publication_year(years, paper.positions)
        if not in_period(year, period):
            continue
        entries = {node: set() for node in endpoints}
        if addresses is not None:
            for pos in paper.positions:
                node = (_text(names[pos]), _country(_text(countries[pos])))
                if node in entries and (address := _text(addresses[pos])):
                    entries[node].add(address)
        title, doi = (
            next((s for pos in paper.positions if (s := _text(column[pos]))), pd.NA)
            if column is not None else pd.NA for column in title_doi
        )
        source_addresses, target_addresses = ("\n".join(sorted(entries[node])) or pd.NA for node in endpoints)
        rows.append((paper.article, title, year, doi, source_addresses, target_addresses))
    return evidence_frame(rows)
