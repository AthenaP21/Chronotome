"""Select one observation per retained publication without modifying bibliographic fusion."""

from __future__ import annotations

import pandas as pd

from .descriptive_bibliometrics import add_internal_mncs
from .export import dataframe_csv, dataframe_excel
from .preprocessing import DATABASE_ORDER


SOURCE_LABELS = {
    "primary": "Primary record",
    **{name: f"{name} only" for name in DATABASE_ORDER},
    "maximum": "Maximum observed",
    "comparison": "Side-by-side comparison",
}


def observed_sources(observations: pd.DataFrame | None) -> tuple[str, ...]:
    if observations is None or observations.empty:
        return ()
    present = set(observations.loc[observations["Cited by"].notna(), "Database"])
    return tuple(name for name in DATABASE_ORDER if name in present)


def citation_view(papers, observations, source):
    """Align by publication ID. Repeated counts from a provider use its maximum, never a sum."""
    if source not in SOURCE_LABELS:
        raise ValueError(f"Unknown citation source: {source!r}")
    if source in {"primary", "comparison"}:
        return papers
    if observations is None or "Chronotome_ID" not in papers:
        raise ValueError("This citation source requires the original citation observations.")
    rows = observations
    if source != "maximum":
        if source not in set(rows["Database"]):
            raise ValueError(f"No {source} observations in the selected collection.")
        rows = rows.loc[rows["Database"] == source]
    counts = rows.groupby("Chronotome_ID", sort=False)["Cited by"].max()
    # Do not leave a previous source's reference set on a projected dataset.
    stale = [col for col in papers if col == "MNCS" or col.startswith("MNCS_")]
    result = papers.drop(columns=stale) if stale else papers.copy(deep=False)
    result["Cited by"] = papers["Chronotome_ID"].map(counts).astype("Float64")
    result["Citation source"] = SOURCE_LABELS[source]
    return result


def compare_citation_sources(papers, observations):
    """One row per publication; independently estimate each source's year-specific baselines."""
    if observations is None or "Chronotome_ID" not in papers:
        raise ValueError("Comparison requires a prepared dataset with citation observations.")
    present = set(observations["Database"])
    providers = [db for db in DATABASE_ORDER if db in present]
    fields = ["Chronotome_ID", "Title", "Publication Year", "Primary Database", "Cited by"]
    subset = papers[fields]
    result = subset[fields[:-1]].copy()
    summary = []
    for mode in ("primary", *providers, "maximum"):
        name = SOURCE_LABELS[mode] if mode not in providers else mode
        data = citation_view(subset, observations, mode)
        scored, _, _ = add_internal_mncs(data[["Publication Year", "Cited by"]])
        for column, metric in (("Cited by", "Citations"), ("MNCS", "MNCS"),
                               ("MNCS_Baseline_Citations", "Year mean"),
                               ("MNCS_Reference_Set_Size", "Reference papers")):
            result[f"{name} · {metric}"] = scored[column]
        counts = data["Cited by"]
        summary.append({"Source": name, "Papers with citation data": counts.count(),
                        "Total papers": len(counts), "Citation coverage (%)": 100 * counts.notna().mean(),
                        "Average citations": counts.mean(), "Papers with MNCS": scored["MNCS"].count()})
    return result, pd.DataFrame(summary)


def comparison_exports(comparison, summary):
    return {
        "citation_comparison.csv": dataframe_csv(comparison),
        "citation_comparison.xlsx": dataframe_excel(comparison, "Source comparison"),
        "citation_source_coverage.csv": dataframe_csv(summary),
    }
