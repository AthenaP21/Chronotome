"""Pair complementary Dimensions export profiles before corpus deduplication."""

from __future__ import annotations

import pandas as pd

from .import_profiles import _ID_PATTERNS, _key
from .io import InputError, normalize_doi
from .preprocessing import _is_missing_scalar, aggregate_provenance


_FULL = "Full record"
_MAPPING = "Bibliometric mapping"


def has_dimensions_pair(selected: list[dict]) -> bool:
    """Only native Dimensions tables in the selected collection are eligible."""
    profiles = {item["profile"] for item in selected if item["database"] == "Dimensions"}
    return {_FULL, _MAPPING} <= profiles


def validate_dimensions_pair(selected: list[dict]) -> None:
    if not has_dimensions_pair(selected) or len({item["collection"] for item in selected}) != 1:
        raise InputError("Select both Dimensions profiles in the same collection to combine them.")
    for item in selected:
        if item["database"] == "Dimensions" and item["profile"] in {_FULL, _MAPPING}:
            if sum(_key(c) == "publication id" for c in item["frame"]) != 1:
                raise InputError(f"{item['name']}: combining requires one Publication ID column. "
                                 "Import independently or check the export.")


def _publication_id(value) -> str | None:
    text = str(value).strip().casefold()
    if _ID_PATTERNS["Dimensions"].fullmatch(text):
        return text.rstrip("/").rsplit("/", 1)[-1]
    return None


def combine_dimensions(merged: pd.DataFrame, selected: list[dict]) -> tuple[pd.DataFrame, list[int], pd.DataFrame]:
    """Join one full and one mapping record per Dimensions publication ID.

    The crosswalk maps every raw position to a zero-based enriched position.
    Report rows are one-based, excluding headers. Neither input is modified.
    """
    validate_dimensions_pair(selected)
    if len(merged) != sum(len(item["frame"]) for item in selected):
        raise InputError("The reviewed files and harmonized records no longer align.")

    # Keep unmatched rows (including absent and malformed identifiers) separate.
    # The first occurrence determines order even if the mapping file came first.
    groups = {}
    offset = 0
    for item in selected:
        frame, profile = item["frame"], item["profile"]
        if item["database"] == "Dimensions" and profile in {_FULL, _MAPPING}:
            column = next(c for c in frame if _key(c) == "publication id")
            for row, value in enumerate(frame[column]):
                pos = offset + row
                pub_id = _publication_id(value)
                group = groups.setdefault(pub_id or pos, {})
                if profile in group:
                    raise InputError(f"Duplicate Dimensions Publication ID {pub_id} in {profile} "
                                     f"({group[profile][1]}, {item['id']}). Check overlapping files "
                                     "or import independently.")
                group[profile] = (pos, item["id"], row + 1)
        offset += len(frame)

    pairs, report = {}, []
    for pub_id, group in groups.items():
        full, full_id, full_row = group.get(_FULL, (None, None, None))
        mapping, mapping_id, mapping_row = group.get(_MAPPING, (None, None, None))
        first = next(iter(group.values()))[0]
        if len(group) == 2:
            doi_a = normalize_doi(merged["DOI"].iat[full])
            doi_b = normalize_doi(merged["DOI"].iat[mapping])
            if pd.notna(doi_a) and pd.notna(doi_b) and doi_a != doi_b:
                raise InputError(f"Conflicting DOIs for Dimensions {pub_id} in {full_id} and "
                                 f"{mapping_id}. Check the records or import independently.")
            pairs[first] = (full, mapping)
            status = "Matched"
        elif isinstance(pub_id, int):
            status = "Missing or invalid ID"
            pub_id = None
        else:
            status = f"{next(iter(group))} only"
        report.append({
            "Publication ID": pub_id, "Status": status,
            "Full record file ID": full_id, "Full record row": full_row,
            "Bibliometric mapping file ID": mapping_id, "Bibliometric mapping row": mapping_row,
            "Enriched row": first,
        })
    del groups

    crosswalk = [-1] * len(merged)
    keep = []
    for pos in range(len(merged)):
        if crosswalk[pos] != -1:
            continue
        crosswalk[pos] = len(keep)
        if pos in pairs:
            full, mapping = pairs[pos]
            crosswalk[max(full, mapping)] = len(keep)
            keep.append(full)
        else:
            keep.append(pos)
    for row in report:
        row["Enriched row"] = crosswalk[row["Enriched row"]] + 1
    result = merged.iloc[keep].reset_index(drop=True)
    if pairs:
        # Coalesce column by column; never expand a many-to-many merge or add counts.
        targets = [crosswalk[pos] for pos in pairs]
        supplement = [mapping for full, mapping in pairs.values()]
        for column in result:
            if column in {"Source Files", "Databases", "Primary Database"}:
                continue
            base = result.loc[targets, column]
            missing = base.isna()
            if column == "DOI":
                missing = base.map(normalize_doi).isna()
            elif column != "Cited References Raw" and not pd.api.types.is_numeric_dtype(base):
                missing = base.map(_is_missing_scalar)
            if missing.any():
                extra = merged[column].iloc[supplement].set_axis(targets)
                result.loc[targets, column] = base.where(~missing, extra)
        files = merged["Source Files"]
        result.loc[targets, "Source Files"] = pd.Series(
            [aggregate_provenance([files.iat[first], files.iat[max(pair)]])
             for first, pair in pairs.items()], index=targets, dtype=object,
        )
    return result, crosswalk, pd.DataFrame(report).astype({
        "Full record row": "Int64", "Bibliometric mapping row": "Int64",
    })
