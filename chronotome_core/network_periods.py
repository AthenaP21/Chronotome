"""Shared paper evidence and inclusive year windows on fixed collaboration maps."""

from collections import Counter
from heapq import nsmallest
from itertools import combinations
from numbers import Integral

import numpy as np
import pandas as pd


def check_period(period):
    if period is not None and (
        len(period) != 2
        or not all(isinstance(y, Integral) and not isinstance(y, bool) for y in period)
        or period[1] < period[0]
    ):
        raise ValueError("A period requires a start year and an end year in chronological order.")


def in_period(year, period):
    return period is None or (year is not None and period[0] <= year <= period[1])


def publication_year(value):
    """An undated or ambiguous paper stays in all-years counts only."""
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return int(number) if number.is_integer() and 1 <= number <= 9999 else None


def evidence_frame(rows) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(rows, columns=[
        "Article_Index", "Title", "Publication Year", "DOI", "Source affiliations", "Target affiliations",
    ])
    frame["Publication Year"] = frame["Publication Year"].astype("Int64")
    return frame


def count_years(graph, edges, papers, *, locations=None):
    """Count the requested graph links; each yielded paper is in the scope denominator.

    Each paper provides a year and its distinct link-eligible institutions (empty
    for excluded consortia). Regional nodes use location tuples for exact matching.
    """
    selected, by_edge = {}, {}
    for first, second in edges:
        if not graph.has_edge(first, second):
            raise ValueError("Select a link from the generated network.")
        by_edge[tuple(sorted((first, second)))] = Counter()
        for node in (first, second):
            selected[node if locations is None else locations[node]] = node
    papers_by_year = Counter()
    for year, institutions in papers:
        papers_by_year[year] += 1
        present = sorted(selected[i] for i in institutions if i in selected)
        for edge in combinations(present, 2):
            if edge in by_edge:
                by_edge[edge][year] += 1
    return {"papers_by_year": dict(papers_by_year), "edges_by_year": {k: dict(v) for k, v in by_edge.items()}}


def period_counts(history, period=None) -> tuple[int, dict]:
    """Return scoped paper and link counts; no period includes undated papers."""
    check_period(period)

    def total(counts):
        return sum(count for year, count in counts.items() if in_period(year, period))

    return total(history["papers_by_year"]), {edge: total(years) for edge, years in history["edges_by_year"].items()}


def rank_link_changes(edges, total_a: int, total_b: int) -> list[str]:
    """Pick up to five displayed links by absolute change in share of eligible papers.

    Require three shared papers in at least one period and a difference of one
    paper per 100 or more. This filters the display; it is not a significance test.
    """
    total_a, total_b = int(total_a), int(total_b)
    if min(total_a, total_b) <= 0:
        return []
    denominator = total_a * total_b

    def candidates():
        for edge in edges:
            a, b = int(edge["a"]), int(edge["b"])
            support = max(a, b)
            # All edges have the same denominator. Compare integer numerators
            # to rank exactly and include changes right at the 1-per-100 cutoff.
            magnitude = abs(b * total_a - a * total_b)
            if support >= 3 and 100 * magnitude >= denominator:
                names = tuple(sorted((edge["u"].casefold(), edge["v"].casefold())))
                endpoints = tuple(sorted((edge["source"], edge["target"])))
                yield -magnitude, -support, names, endpoints, edge["id"]

    return [candidate[-1] for candidate in nsmallest(5, candidates())]
