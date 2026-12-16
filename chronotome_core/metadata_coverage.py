"""Metadata availability in retained input records and in the fused corpus."""

from __future__ import annotations

from collections import Counter
import json

import numpy as np
import pandas as pd

from .export import dataframe_csv, dataframe_excel, figure_pdf, figure_png, figure_svg, release_figures
from .import_profiles import _key
from .io import normalize_doi
from .linked_tables import _count, source_identity
from .preprocessing import DATABASE_DISPLAY_NAMES, DATABASE_ORDER, deduplicate, select_author_text


_FIELDS = (
    "Title", "Publication Year", "Source Title", "Document Type", "DOI", "Authors",
    "Affiliations", "Abstract", "Author Keywords", "Keywords Plus", "Scopus Indexed Keywords",
    "MeSH", "OpenAlex Keywords", "OpenAlex Topics", "Cited by", "References", "Funding", "Open Access",
)
_COMBINED = {
    "Authors": ("Authors", "Author Full Names"),
    "References": ("Cited References Raw", "Cited Reference Count"),
    "Funding": ("Funding Orgs", "Funding Text"),
}
_LINKED = {
    "References": ("referenced works", "referenced work ids", "referenced works count", "linked reference count"),
    "MeSH": ("mesh terms", "mesh"),
    "Funding": ("supporting grants", "grant identifiers", "acknowledgements", "acknowledgments"),
    "Open Access": ("open access", "open access status", "open access oa status", "oa status",
                    "open access is oa", "is oa", "open access url", "open access oa url", "oa url"),
}
_OPENALEX = {
    "OpenAlex Keywords": ("keywords", "openalex keywords", "de", "kw"),
    "OpenAlex Topics": ("topics", "openalex topics", "primary topic", "primary openalex topic"),
    "Funding": ("awards", "grants", "funder details"),
}
_FUSED = "After fusion"


def _linked_columns(item):
    """Only recognize linked observations with the same source semantics as the importer."""
    labels = {_key(column): column for column in item["frame"]}
    names = _LINKED.copy()
    if item["database"] == "PubMed":
        names["MeSH"] += ("mh",)
        names["Funding"] += ("grant details",)
    if item["database"] == "OpenAlex":
        for field, additional in _OPENALEX.items():
            names[field] = names.get(field, ()) + additional
    return {field: [labels[name] for name in aliases if name in labels]
            for field, aliases in names.items()}


def _has_value(value):
    if isinstance(value, str):
        return bool(value) and not value.isspace()
    return pd.notna(value)


def _linked_value(value, field):
    """Exclude empty structured containers; an explicit closed access status is present."""
    if isinstance(value, str):
        value = value.strip()
        if value.startswith(("[", "{")):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError):
                return False
    if isinstance(value, list):
        return any(_linked_value(entry, field) for entry in value)
    if isinstance(value, dict):
        if field == "Open Access":
            return any(_has_value(value.get(k)) for k in ("is_oa", "oa_status", "oa_url"))
        if field in {"MeSH", "OpenAlex Keywords", "OpenAlex Topics"}:
            return any(_has_value(value.get(k)) for k in ("display_name", "descriptor_name", "name"))
        return any(_has_value(v) for v in value.values() if not isinstance(v, (list, dict)))
    return _has_value(value)


def _present(frame, field, mapped):
    mask = np.zeros(len(frame), dtype=bool)
    for column in _COMBINED.get(field, (field,)):
        if column not in mapped or column not in frame:
            continue
        if field == "Authors":
            return select_author_text(frame).map(_has_value).to_numpy(dtype=bool)
        if field == "DOI":
            return frame[column].map(normalize_doi).notna().to_numpy()
        if column == "Cited Reference Count":
            mask |= frame[column].gt(0).fillna(False).to_numpy(dtype=bool)
        elif column in {"Publication Year", "Cited by"}:
            mask |= frame[column].notna().to_numpy()
        else:
            mask |= frame[column].map(_has_value).to_numpy(dtype=bool)
    return mask


def metadata_coverage(harmonized: pd.DataFrame, final: pd.DataFrame, selected: list,
                      *, row_ids=None, crosswalk=None) -> pd.DataFrame:
    """Compute percent populated, not percent missing. A field absent from a source is NaN.

    Source denominators are original export rows contributing to retained papers,
    including duplicate and complementary records. The last column counts distinct
    retained publications. Linked observations count once per paper after fusion.
    """
    if sum(len(item["frame"]) for item in selected) != len(harmonized):
        raise ValueError("Coverage requires input rows before enrichment or fusion.")
    if row_ids is None:
        # Standalone callers can supply the harmonized table without the runner's audit.
        _, _, audit = deduplicate(harmonized, {}, include_audit=True,
                                  fallback_identity=source_identity(selected, range(len(harmonized))))
        row_ids = audit["row_ids"]
    positions = pd.Index(final["Chronotome_ID"]).get_indexer(row_ids)
    if crosswalk is not None and not isinstance(crosswalk, range):
        positions = positions[crosswalk]
    if len(positions) != len(harmonized):
        raise ValueError("Input and retained record identifiers are not aligned.")

    linked_masks = {}
    totals = Counter()
    counts = {}
    offset = 0
    for item in selected:
        source = DATABASE_DISPLAY_NAMES[item["database"]]
        fields = counts.setdefault(source, Counter())
        raw = item["frame"]
        end = offset + len(raw)
        frame = harmonized.iloc[offset:end]
        targets = positions[offset:end]
        offset = end
        retained = targets >= 0
        totals[source] += int(retained.sum())
        if not retained.any():
            continue
        mapped = {label for name, label in item["mapping"].items() if name in raw}
        extra = _linked_columns(item)
        for field in _FIELDS:
            columns = extra.get(field, ())
            if not columns and mapped.isdisjoint(_COMBINED.get(field, (field,))):
                continue
            present = _present(frame, field, mapped)
            for column in columns:
                if field == "References" and _key(column).endswith(" count"):
                    linked = raw[column].map(lambda v: bool(_count(v)))
                else:
                    linked = raw[column].map(lambda v: _linked_value(v, field))
                mask = linked.to_numpy(dtype=bool) & retained
                if field not in linked_masks:
                    linked_masks[field] = np.zeros(len(final), dtype=bool)
                linked_masks[field][targets[mask]] = True
                present |= mask
            fields[field] += int((present & retained).sum())

    table = pd.DataFrame(index=pd.Index(_FIELDS, name="Field"), dtype=float)
    for source in DATABASE_ORDER:
        if source in counts:
            table[source] = pd.Series({k: 100 * v / totals[source] for k, v in counts[source].items()}, dtype=float)
    totals[_FUSED] = len(final)
    fused = {}
    for field in table.dropna(how="all").index:
        present = _present(final, field, final.columns)
        if field in linked_masks:
            present |= linked_masks[field]
        fused[field] = 100 * int(present.sum()) / len(final)
    table[_FUSED] = pd.Series(fused, dtype=float)
    table.attrs["records"] = dict(totals)
    return table


def _heatmap(table):
    """Use vector cells and labels in the PDF and SVG, with the same scale for every source."""
    from matplotlib import colormaps
    from matplotlib.figure import Figure

    rows, cols = table.shape
    counts = table.attrs.get("records", {})
    labels = [str(c) + (f"\n(n = {counts[c]:,})" if c in counts else "") for c in table]
    fig = Figure(figsize=(max(6.2, 2.45 + 1.38 * cols), 1.6 + 0.32 * rows), facecolor="white")
    ax = fig.subplots()
    fig.subplots_adjust(left=1.95 / fig.get_figwidth(), right=.98, bottom=.105, top=.856)
    fig.text(.5, .958, "Metadata coverage (%)", ha="center", weight="bold", fontsize=14, color="#263238")
    cmap = colormaps["cividis"].with_extremes(bad="#EBEDF0")
    values = table.to_numpy(dtype=float)
    ax.pcolormesh(values, cmap=cmap, vmin=0, vmax=100, edgecolors="white", linewidth=.8)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(cols) + .5, labels, fontsize=9)
    ax.set_yticks(np.arange(rows) + .5, table.index, fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6, colors="#263238")
    ax.get_xticklabels()[-1].set_weight("bold")
    ax.axvline(cols - 1, color="white", linewidth=3)
    ax.spines[:].set_visible(False)
    for (row, col), value in np.ndenumerate(values):
        text = "—" if np.isnan(value) else f"{value:.1f}".removesuffix(".0")
        ax.text(col + .5, row + .5, text, ha="center", va="center", fontsize=9.5,
                color="white" if value < 50 else "#111722",
                weight="bold" if col == cols - 1 else "normal")
    fig.text(.03, .048, "—   Field unavailable", fontsize=9, color="#465158")
    return fig


def coverage_exports(table: pd.DataFrame) -> dict[str, bytes]:
    """Export a numeric table and the matching labeled coverage matrix."""
    data = table.reset_index()
    files = {
        "metadata_coverage.csv": dataframe_csv(data),
        "metadata_coverage.xlsx": dataframe_excel(data, "Metadata coverage"),
    }
    figure = _heatmap(table)
    try:
        files["metadata_coverage.png"] = figure_png(figure, dpi=300)
        files["metadata_coverage.pdf"] = figure_pdf(figure)
        files["metadata_coverage.svg"] = figure_svg(figure)
    finally:
        release_figures([figure])
    return files
