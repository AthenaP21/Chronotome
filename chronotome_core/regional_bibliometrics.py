"""Regional research networks from resolved affiliation addresses."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from functools import lru_cache
from itertools import combinations, groupby, product
from math import isfinite
from numbers import Integral, Real
from typing import NamedTuple

import networkx as nx
import pandas as pd

from .regions import canonicalize_region_country


PUBLICATION_TYPES = ("All", "MCP", "SCP")

_Location = tuple[str, str]  # Distinguish same-named institutions internally.

_REQUIRED_COLUMNS = ("Article_Index", "Institution_Extracted", "Country_Standardized")
_NODE_COLUMNS = ("Node ID", "Institution", "In region", "Publications")
_EDGE_COLUMNS = ("Source", "Target", "Institution 1", "Institution 2", "Shared papers", "Scope")
_UNKNOWN = {"", "<na>", "nan", "none", "null", "missing/incomplete institution data"}


@lru_cache(maxsize=512)
def _country(value: str) -> str | None:
    return None if value.casefold() in _UNKNOWN else canonicalize_region_country(value)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


class _ScopedArticle(NamedTuple):
    article: object
    positions: Collection[int]
    locations: set[_Location]
    regional: set[_Location]
    oversized: bool
    unresolved: int


def _matches_publication_type(article, observed_count, publication_type, article_country_counts):
    if publication_type == "All":
        return True
    count = observed_count if article_country_counts is None else article_country_counts.get(article)
    if (not isinstance(count, Real) or isinstance(count, bool)
            or not isfinite(count) or count != int(count)):
        return False
    return count >= 2 if publication_type == "MCP" else count == 1


def _scoped_articles(affiliations, region, publication_type, article_country_counts, max_institutions):
    """Group actual address entries once per paper; apply the same scope to counts and evidence."""
    ids, names, countries = (affiliations[column].array for column in _REQUIRED_COLUMNS)
    identifiers = affiliations["Article_Index"]
    if not identifiers.hasnans and identifiers.is_monotonic_increasing:
        groups = ((article, tuple(rows)) for article, rows in groupby(range(len(ids)), key=ids.__getitem__))
    else:
        groups = affiliations.groupby("Article_Index", sort=True, observed=True).indices.items()
    for article, positions in groups:
        locations: set[_Location] = set()
        article_countries: set[str] = set()
        unresolved = 0
        for position in positions:
            name = _text(names[position])
            country = _country(_text(countries[position]))
            if country:
                article_countries.add(country)
            if name.casefold() in _UNKNOWN or country is None:
                unresolved += 1
            else:
                locations.add((name, country))
        matches = _matches_publication_type(article, len(article_countries), publication_type, article_country_counts)
        regional = {node for node in locations if node[1] in region} if matches else set()
        yield _ScopedArticle(article, positions, locations, regional, len(locations) > max_institutions, unresolved)


def _edge(first: _Location, second: _Location) -> tuple[_Location, _Location]:
    return (first, second) if first < second else (second, first)


def _scope(first: _Location, second: _Location, countries: set[str]) -> str:
    return "Within region" if first[1] in countries and second[1] in countries else "With external partner"


def regional_analysis(
    affiliations: pd.DataFrame,
    countries: Collection[str],
    *,
    include_external: bool = False,
    publication_type: str = "All",
    article_country_counts: pd.Series | None = None,
    min_shared_papers: int = 1,
    max_institutions_per_paper: int = 50,
) -> dict:
    """Rank primary affiliations and count shared papers for each pair of institutions.

    Publication filters refer to the whole paper. A supplied count series is
    indexed by Article_Index and authoritative, including missing counts. If
    omitted, counts come from all affiliation addresses in the supplied table.
    Reviewed joint-affiliation credits are not independent network evidence.
    """
    if any(column not in affiliations for column in _REQUIRED_COLUMNS):
        raise ValueError("Regional analysis requires resolved article, institution, and country affiliation fields.")
    if isinstance(countries, (str, bytes)) or not len(countries):
        raise ValueError("Select at least one regional country or territory.")
    if publication_type not in PUBLICATION_TYPES:
        raise ValueError("Publication type must be All, MCP or SCP.")
    if article_country_counts is not None and (
        not isinstance(article_country_counts, pd.Series) or not article_country_counts.index.is_unique
    ):
        raise ValueError("Article country counts must be a Series indexed by unique Article_Index values.")
    region = set()
    for country in countries:
        resolved = _country(_text(country))
        if not resolved:
            raise ValueError(f"Unrecognized regional country or territory: {country!r}.")
        region.add(resolved)
    for value, lower, name in (
        (min_shared_papers, 1, "Minimum shared papers"),
        (max_institutions_per_paper, 2, "Maximum institutions per paper"),
    ):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < lower:
            raise ValueError(f"{name} must be a whole number of at least {lower}.")
    regional_counts: Counter[_Location] = Counter()
    external_counts: Counter[_Location] = Counter()
    pair_counts: Counter[tuple[_Location, _Location]] = Counter()
    unresolved_rows = int(affiliations["Article_Index"].isna().sum())
    regional_papers = large_papers = 0
    for paper in _scoped_articles(affiliations, region, publication_type, article_country_counts, max_institutions_per_paper):
        unresolved_rows += paper.unresolved
        if not paper.regional:
            continue
        regional_papers += 1
        regional_counts.update(paper.regional)
        external = paper.locations - paper.regional if include_external else set()
        external_counts.update(external)
        if paper.oversized:
            large_papers += 1
            continue
        pair_counts.update(combinations(sorted(paper.regional), 2))
        pair_counts.update(_edge(first, second) for first, second in product(paper.regional, external))

    retained = [
        (first, second, count)
        for (first, second), count in pair_counts.items() if count >= min_shared_papers
    ]
    del pair_counts
    retained.sort(key=lambda row: (-row[2], row[0], row[1]))
    locations = sorted(
        {*regional_counts, *(node for first, second, _ in retained for node in (first, second))},
        key=lambda node: (node[0].casefold(), node[0], node[1]),
    )
    ids = {node: f"I{i}" for i, node in enumerate(locations, 1)}
    graph = nx.Graph()
    node_rows = []
    for node in locations:
        name, country = node
        in_region = country in region
        publications = int(regional_counts[node] if in_region else external_counts[node])
        graph.add_node(ids[node], institution=name, in_region=in_region, publications=publications)
        node_rows.append((ids[node], name, in_region, publications))

    edge_rows = []
    for first, second, count in retained:
        scope = _scope(first, second, region)
        graph.add_edge(ids[first], ids[second], weight=int(count), scope=scope)
        edge_rows.append((ids[first], ids[second], first[0], second[0], count, scope))

    nodes = pd.DataFrame(node_rows, columns=_NODE_COLUMNS).sort_values(
        ["In region", "Publications", "Institution"],
        ascending=[False, False, True], ignore_index=True,
    )
    metadata = {
        "regional_papers": regional_papers,
        "regional_institutions": len(regional_counts),
        "network_nodes": graph.number_of_nodes(),
        "network_edges": graph.number_of_edges(),
        "excluded_large_papers": large_papers,
        "unresolved_affiliation_rows": unresolved_rows,
        "countries": sorted(region),
        "publication_type": publication_type,
        "include_external": bool(include_external),
        "min_shared_papers": int(min_shared_papers),
        "max_institutions_per_paper": int(max_institutions_per_paper),
    }
    warnings = []
    if not regional_counts:
        warnings.append("No resolved institution affiliations matched the selected countries.")
    if unresolved_rows:
        warnings.append(f"{unresolved_rows:,} affiliation rows lacked a usable article, institution, or country and were not counted.")
    if large_papers:
        warnings.append(f"{large_papers:,} large-consortium papers contribute to publication counts but not network links.")
    return {
        "metadata": metadata,
        "tables": {
            "institution_ranking": nodes.loc[nodes["In region"].eq(True)].reset_index(drop=True),
            "network_nodes": nodes,
            "network_edges": pd.DataFrame(edge_rows, columns=_EDGE_COLUMNS),
            "analysis_summary": pd.DataFrame(
                [(key.replace("_", " ").capitalize(), value) for key, value in metadata.items() if key != "countries"],
                columns=["Measure", "Value"],
            ),
        },
        "graph": graph,
        "_node_locations": {identifier: location for location, identifier in ids.items()},
        # Keep the original classification source by reference. The address
        # table alone can omit countries with an unresolved institution.
        "_article_country_counts": article_country_counts if publication_type != "All" else None,
        "warnings": warnings,
    }
