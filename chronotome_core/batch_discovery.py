"""Select, run and package the guided discovery reports without a Streamlit session."""

from __future__ import annotations

from collections.abc import Mapping
import json
from math import isfinite


DISCOVERY_REPORTS = {
    "partnerships": "Research partnerships",
    "database_sensitivity": "Database sensitivity",
    "radar": "Emerging research radar",
    "lineages": "Research lineages",
    "diversity": "Knowledge diversity",
}
_SETTINGS = {
    "partnerships": {"institution", "min_papers", "top_k", "cutoff_year"},
    "database_sensitivity": {"term_source", "top_n"},
    "radar": {"entity", "ngram", "min_documents", "max_entities", "s", "gamma",
              "incomplete_years", "include_incomplete"},
    "lineages": {"periods", "entity", "ngram", "min_documents", "max_terms", "similarity",
                 "matching_mode", "primary_threshold", "secondary_threshold"},
    "diversity": {"system", "participation"},
}


def _validate_options(report, options):
    """Reject bad configuration before it can look like missing evidence in the manifest."""
    if report not in DISCOVERY_REPORTS:
        raise ValueError(f"Unknown discovery report: {report}")
    if not isinstance(options, Mapping):
        raise ValueError(f"Expected a mapping of settings for {report}.")
    unknown = set(options).difference(_SETTINGS[report])
    if unknown:
        raise ValueError(f"Unknown setting(s) for {report}: " + ", ".join(sorted(map(str, unknown))))
    opts = dict(options)
    for name in ("institution", "system", "cutoff_year", "periods", "incomplete_years"):
        if opts.get(name) is None:
            opts.pop(name, None)
    for name in ("participation", "include_incomplete"):
        if name in opts and not isinstance(opts[name], bool):
            raise ValueError(f"{name} must be true or false.")
    for name, low, high in (
        ("ngram", 2 if opts.get("entity") == "concepts" else 1, 4),
        ("max_terms", 2, 250), ("max_entities", 1, 5000),
        ("top_k", 1, 100), ("top_n", 1, 100), ("cutoff_year", 1, 9999),
        ("min_papers", 1, None), ("min_documents", 1, None),
    ):
        if name in opts:
            value = opts[name]
            if type(value) is not int or value < low or (high is not None and value > high):
                raise ValueError(f"Invalid {report} setting: {name}.")
    for name in ("s", "gamma"):
        if name in opts:
            value = opts[name]
            if type(value) not in (int, float) or not isfinite(value) or value <= (1 if name == "s" else 0):
                raise ValueError(f"Invalid {report} setting: {name}.")
    if "institution" in opts:
        if not isinstance(opts["institution"], str) or not opts["institution"].strip():
            raise ValueError("Provide the resolved institution name or omit it for automatic selection.")
        opts["institution"] = opts["institution"].strip()
    if "system" in opts:
        from .diversity import CLASSIFICATION_SYSTEMS
        if opts["system"] not in CLASSIFICATION_SYSTEMS:
            raise ValueError("Choose a supported classification system.")
    if "term_source" in opts:
        from .database_sensitivity import TERM_FIELDS
        if not isinstance(opts["term_source"], str) or opts["term_source"] not in TERM_FIELDS:
            raise ValueError("Choose a recognized vocabulary source.")
    if report == "radar":
        from .discovery_terms import ENTITY_FIELDS
        entity = opts.get("entity", "terms")
        if not isinstance(entity, str) or entity not in ENTITY_FIELDS:
            raise ValueError("Choose an existing radar entity.")
        if "incomplete_years" in opts:
            values = opts["incomplete_years"]
            if not isinstance(values, (list, tuple)) or any(type(y) is not int or not 1 <= y <= 9999 for y in values):
                raise ValueError("Provide a sequence of incomplete publication years.")
            opts["incomplete_years"] = tuple(sorted(set(values)))
    if report == "lineages":
        from .discovery_terms import VOCABULARY_ENTITIES
        from .lineages import SIMILARITIES, normalize_periods, resolve_matching
        if opts.get("entity", "terms") not in VOCABULARY_ENTITIES:
            raise ValueError("Lineages require terms, concepts or keywords.")
        if "similarity" in opts and (not isinstance(opts["similarity"], str) or opts["similarity"] not in SIMILARITIES):
            raise ValueError("Choose a supported similarity measure.")
        resolve_matching(
            opts.get("matching_mode"), opts.get("primary_threshold"), opts.get("secondary_threshold"),
        )
        if "periods" in opts:
            opts["periods"] = normalize_periods(opts["periods"])
    return opts


def normalize_discovery_settings(settings):
    """Preserve explicit overrides, leaving data-dependent defaults until after resolution."""
    if settings is None:
        return {}
    if not isinstance(settings, Mapping):
        raise ValueError("discovery_settings must be a mapping keyed by report.")
    return {key: _validate_options(key, options) for key, options in settings.items()}


def _calculate(report, papers, options, ingestion, resolution, limit):
    if report == "database_sensitivity":
        from .database_sensitivity import database_sensitivity
        return database_sensitivity(papers, ingestion=ingestion, resolution=resolution,
                                    max_institutions_per_paper=limit, include_archive=False, **options)
    if report == "diversity":
        from .diversity import classification_systems, run_diversity
        linked = ingestion.get("linked_tables", {})
        systems = classification_systems(papers, linked)
        if not systems:
            raise ValueError("No subject classifications are available in this collection.")
        options.setdefault("system", systems[0])
        return run_diversity(papers, linked_tables=linked, max_institutions_per_paper=limit, **options)
    if report == "partnerships":
        from .partnerships import discover_partnerships, institution_counts
        if "institution" not in options:
            # At a backtest cutoff even the automatic focus must ignore later publications.
            counts = institution_counts(papers, cutoff_year=options.get("cutoff_year"),
                                        max_institutions_per_paper=limit)
            if not counts:
                raise ValueError("No eligible institutions in this selection.")
            options["institution"] = min(counts, key=lambda n: (-counts[n], n))
        result = discover_partnerships(papers, max_institutions_per_paper=limit, **options)
        if result["tables"]["suggestions"].empty:
            result["warnings"] = ["No unlinked candidates with shared evidence for " + options["institution"] + "."]
        return result
    if report == "radar":
        from .radar import run_radar
        result = run_radar(papers, **options)
        if result["bursts"].empty:
            result["warnings"] = ["No bursts detected with these settings."]
    else:
        from .discovery_terms import dated_years
        from .lineages import default_periods, run_lineages
        if "periods" not in options:
            options["periods"] = default_periods(sorted(set(dated_years(papers)) - {0}))
        result = run_lineages(papers, **options)
        if result["transitions"].empty:
            result["warnings"].append(result["metadata"]["matching_summary"])
    # Both time-based stages expose their tables directly in the guided API.
    return {"metadata": result["metadata"], "warnings": result.get("warnings", []),
            "tables": {k: v for k, v in result.items() if k not in ("metadata", "warnings")}}


def _plots(report, result, exports):
    if report == "lineages":
        from .discovery_figures import _alluvial_svg
        exports["Plots/thematic_evolution.svg"] = _alluvial_svg(result["tables"])
        return
    if report not in ("radar", "diversity"):
        return
    from .discovery_figures import burst_timeline, category_shares
    from .export import figure_pdf, figure_png, figure_svg, release_figures
    if report == "radar":
        name, fig = "burst_timeline", burst_timeline(result["tables"])
    else:
        name, fig = "category_shares", category_shares(result)
    if fig is not None:
        try:
            exports[f"Plots/{name}.png"] = figure_png(fig)
            exports[f"Plots/{name}.pdf"] = figure_pdf(fig)
            exports[f"Plots/{name}.svg"] = figure_svg(fig)
        finally:
            release_figures([fig])


def run_discovery_report(report, papers, *, settings=None, ingestion=None, resolution=None,
                         max_institutions_per_paper=50, include_archive=False):
    """Run one report using the existing analysis and resolved, per-paper evidence."""
    from .export import _exportable_frame, dataframe_csv
    from .runner import _attach_archive, _regional_workbook

    options = _validate_options(report, {} if settings is None else settings)
    result = _calculate(report, papers, options, ingestion or {}, resolution, max_institutions_per_paper)
    result["metadata"]["n_documents"] = len(papers)
    warnings = result.setdefault("warnings", [])
    exports = result.setdefault("exports", {})
    if report != "database_sensitivity":  # Already exports its own UpSet figure and workbook.
        tables = {name: _exportable_frame(table) for name, table in result["tables"].items() if len(table.columns)}
        for name, table in tables.items():
            exports[f"Results/{name}.csv"] = dataframe_csv(table)
        exports[f"Results/{report}.xlsx"] = _regional_workbook(tables, max_rows=1_048_575)
        _plots(report, result, exports)
    exports["Results/settings.json"] = json.dumps(
        {**result["metadata"], "notes": warnings}, ensure_ascii=False, indent=2, allow_nan=False,
    ).encode("utf-8")
    _attach_archive(exports, f"chronotome_{report}.zip", include_archive)
    return result
