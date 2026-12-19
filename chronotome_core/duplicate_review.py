"""Evidence and decisions for comparing papers after automatic matching."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256

import pandas as pd

from .duplicate_candidates import find_duplicate_candidates

MERGE = "Merge records"
SEPARATE = "Keep separate"


def _reason(left, right) -> str:
    fields = []
    for column, label in (("DOI", "DOI"), ("Publication Year", "Year"), ("Title", "Title")):
        a, b = left[column], right[column]
        if pd.isna(a) or pd.isna(b):
            if pd.notna(a) or pd.notna(b):
                fields.append(f"{label} missing on one side")
        elif str(a).casefold() != str(b).casefold():
            fields.append(f"{label} differs")
    return " · ".join(fields) or "Incomplete matching fields"


def duplicate_review(frame: pd.DataFrame, decisions: Mapping[str, str] | None) -> dict:
    """Bind each choice to the two publications as actually shown to the researcher.

    The automatic output is already sorted by citation count and input order.
    Preserve this order for the primary record, independently of display order.
    """
    candidates = find_duplicate_candidates(frame)
    selected = frame["Chronotome_ID"].isin(
        set(candidates["Left ID"]) | set(candidates["Right ID"])
    )
    papers = frame.loc[selected].set_index("Chronotome_ID")
    # Bind choices to this evidence, not pair positions, which may change between uploads.
    fingerprints = {uid: sha256(row.to_json().encode()).hexdigest() for uid, row in papers.iterrows()}
    rows = []
    for left, right, score in candidates.itertuples(index=False, name=None):
        a, b = papers.loc[left], papers.loc[right]
        first, second = (a, b) if papers.index.get_loc(left) < papers.index.get_loc(right) else (b, a)
        signature = "|".join((left, right, fingerprints[left], fingerprints[right], first.name))
        pair_id = sha256(signature.encode()).hexdigest()[:32]
        doi = first["DOI"] if pd.notna(first["DOI"]) else second["DOI"]
        year = first["Publication Year"]
        rows.append((pair_id, left, right, score, _reason(a, b), first.name,
                     doi, year if pd.notna(year) else second["Publication Year"]))
    pairs = pd.DataFrame(rows, columns=[
        "Pair ID", "Left ID", "Right ID", "Abstract overlap", "Reason", "Primary ID",
        "Retained DOI", "Retained year",
    ])
    if decisions is not None:
        if not isinstance(decisions, Mapping) or set(decisions) != set(pairs["Pair ID"]):
            raise ValueError("Review every pair for this import. The decisions are incomplete or out of date.")
        if any(not isinstance(d, str) or d not in (MERGE, SEPARATE) for d in decisions.values()):
            raise ValueError("Choose Merge records or Keep separate for each pair.")
    pairs["Decision"] = pairs["Pair ID"].map(dict(decisions or {})).astype("string")
    pairs["Merged ID"] = pd.Series(pd.NA, index=pairs.index, dtype="string")
    merges = pairs.loc[pairs["Decision"].eq(MERGE)]
    if pd.concat([merges["Left ID"], merges["Right ID"]]).duplicated().any():
        raise ValueError("A paper can be merged with only one other paper. Review the overlapping pairs.")
    return {"pairs": pairs, "papers": papers, "automatic_count": len(frame),
            "warning": candidates.attrs.get("warning")}


def review_table(review: dict) -> pd.DataFrame:
    """Export the two original publication identities, even if they now share one ID."""
    pairs, papers = review["pairs"], review["papers"]
    result = pairs.copy()
    for side in ("Left", "Right"):
        for column in ("Primary Database", "Source Files", "Title", "DOI", "Publication Year", "Cited by"):
            result[f"{side} {column}"] = pairs[f"{side} ID"].map(papers[column])
    result.rename(columns={"Primary ID": "Primary ID if merged", "Retained DOI": "DOI if merged",
                           "Retained year": "Year if merged"}, inplace=True)
    return result
