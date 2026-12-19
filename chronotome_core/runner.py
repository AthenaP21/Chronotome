"""Canonical stage runners and full-workflow orchestration for Chronotome."""

from __future__ import annotations

import pandas as pd
import io
import json
import zipfile
import networkx as nx
import gc
import os
import sys
from collections.abc import Collection, Iterable, Mapping
from datetime import datetime

try:  # ``resource`` is unavailable on Windows.
    import resource
except ImportError:  # pragma: no cover - exercised on Windows installations
    resource = None

from .advanced_analyses import ADVANCED_ANALYSES, run_advanced_bibliometric_analysis
from .batch_discovery import DISCOVERY_REPORTS, run_discovery_report
from .cleaning_review import CleaningDecision, apply_cleaning_decisions, serialize_cleaning_decisions
from .export import (
    dataframe_csv, dataframe_excel, figure_pdf, figure_png,
    figure_svg, raster_export_policy, release_figures,
)
from .entity_resolution import resolve_entities
from .descriptive_bibliometrics import add_internal_mncs, run_descriptive_bibliometrics
from .dimensions import combine_dimensions
from .duplicate_review import review_table
from .geographic_bibliometrics import (
    advanced_country_analysis, country_case_study_analysis,
    geographic_distribution_analysis,
)
from .import_review import inspect_imports, plan_for_sources, review_imports, source_verification
from .readiness import dataset_readiness, limitations
from .metadata_coverage import metadata_coverage, coverage_exports
from .citation_sources import SOURCE_LABELS, citation_view, compare_citation_sources, comparison_exports
from .institutional_bibliometrics import (
    GLOBAL_INSTITUTIONAL_MODES, institutional_analysis, institutional_community_visualization,
)
from .lexical_stats import NGRAM_MODES, QUERY_MODES, RANKINGS, normalize_thesaurus, phrase_words
from .map_term_sources import SINGLE_TEXT_FIELDS
from .preprocessing import apply_time_filter, deduplicate, harmonize, select_author_text
from .project import project_descriptor
from .vocabulary import normalize_vocabulary_sources, quoted_prose_sources, vocabulary_frame
from .thematic_bibliometrics import (
    DEFAULT_BLOCKLIST_PHRASES, DEFAULT_NOISE_LISTS,
    advanced_thematic_analysis, final_topic_models,
    thematic_preprocessing, topic_model_evaluation,
)
from .workflow_plan import WORKFLOW_DEFAULTS, map_uses_thematic_input, normalize_workflow_config, workflow_plan


DEFAULT_CONFIG: dict[str, object] = {
    **WORKFLOW_DEFAULTS,
    "citation_source": "primary",
    "enable_time_filter": True,
    "collection_year": None,
    "top_n": 10,
    "min_source_papers": 5,
    "max_source_title_length": 30,
    "country_min_papers": 5,
    "institutional_top_n_plot": 30,
    "max_institutions_per_paper": 50,
    "topic_k_values": tuple(range(3, 11)),
    "thematic_min_df": None,
    "thematic_max_df": 0.90,
    "thematic_search_string": "",
    "thematic_vocabulary_sources": None,
    "thematic_ngram_mode": "source_adjacent",
    "thematic_query_mode": "exact_phrase",
    "thematic_protected_phrases": (),
    "thematic_thesaurus": None,
    "thematic_ranking": "term_frequency",
    "thematic_compare_query": False,
    "term_map_config": None,
    "term_map_text_field": "Processed_Text",
    "topic_model_min_df": 2,
    "topic_bin_duration": 5,
    "community_top_n_global": 50,
}


def resolve_config(
    supplied_config: Mapping[str, object] | None,
) -> dict[str, object]:
    """Return the canonical workflow configuration and reject stale options."""
    supplied = dict(supplied_config or {})
    unknown = sorted(str(key) for key in set(supplied) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(
            "Unknown Chronotome configuration key(s): " + ", ".join(unknown)
        )
    config = normalize_workflow_config({**DEFAULT_CONFIG, **supplied})
    if not isinstance(config["citation_source"], str) or config["citation_source"] not in SOURCE_LABELS:
        raise ValueError(f"citation_source must be one of: {', '.join(SOURCE_LABELS)}.")
    config["thematic_vocabulary_sources"] = normalize_vocabulary_sources(config["thematic_vocabulary_sources"])
    for key, choices in (("thematic_ngram_mode", NGRAM_MODES), ("thematic_query_mode", QUERY_MODES),
                         ("thematic_ranking", RANKINGS)):
        if config[key] not in choices:
            raise ValueError(f"{key} must be one of: {', '.join(choices)}.")
    expressions = config["thematic_protected_phrases"]
    if not isinstance(expressions, Collection) or isinstance(expressions, (str, bytes, Mapping)):
        raise ValueError("thematic_protected_phrases must be a collection of phrases.")
    config["thematic_protected_phrases"] = tuple(sorted({" ".join(phrase_words(p)) for p in expressions}))
    if config["thematic_thesaurus"] is not None:
        normalized = normalize_thesaurus(config["thematic_thesaurus"])
        config["thematic_thesaurus"] = {" ".join(k): " ".join(v) for k, v in normalized.items()}
    if not isinstance(config["thematic_compare_query"], bool) or not isinstance(config["thematic_search_string"], str):
        raise ValueError("thematic_compare_query must be a boolean and thematic_search_string must be text.")
    if config["thematic_compare_query"] and not (
        config["run_thematic_preprocessing"] and config["thematic_search_string"].strip()
        and config["thematic_query_mode"] != "off"
    ):
        raise ValueError("Select the lexical report and enter a query to compare exclusions.")
    if config["term_map_config"] is not None:
        from .term_mapping import resolve_term_map_config
        if not isinstance(config["term_map_config"], Mapping):
            raise ValueError("term_map_config must be a mapping of term map settings.")
        resolve_term_map_config({"term_source": "concepts", **config["term_map_config"]})
    if config["thematic_ngram_mode"] == "filtered_tokens":
        from .workflow_plan import uses_concepts
        if uses_concepts(config):
            raise ValueError("Concepts require source_adjacent preprocessing. Choose overlapping n-grams for filtered_tokens.")
    if config["term_map_text_field"] not in SINGLE_TEXT_FIELDS:
        raise ValueError(f"term_map_text_field must be one of: {', '.join(SINGLE_TEXT_FIELDS)}.")
    return config


def _attach_archive(files: dict[str, bytes], archive_name: str, enabled=True) -> None:
    """Attach a ZIP only for interactive single-stage downloads."""
    if not enabled:
        return
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    files[archive_name] = archive_buffer.getvalue()


def _rss_megabytes() -> float:
    """Return current RSS on Linux and a safe peak-RSS fallback elsewhere."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as handle:
            resident_pages = int(handle.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024 ** 2)
    except (OSError, ValueError, IndexError):
        if resource is None:
            return float("nan")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 ** 2) if sys.platform == "darwin" else rss / 1024


def _release_result_figures(result: dict) -> None:
    figures = list(result.get("figures", {}).values())
    if result.get("figure") is not None:
        figures.append(result["figure"])
    release_figures(figures)


def prisma_table(report: dict) -> pd.DataFrame:
    total_loaded = sum(report["source_counts"].values())
    total_removed = (report["removed_by_doi"] + report["removed_by_title_year"]
                     + report["removed_by_review"] + report.get("excluded_by_time_filter", 0))
    rows = [
        *(("Identification", f"Records identified from {source}", count)
          for source, count in report["source_counts"].items()),
        ("Identification", "Total records loaded", total_loaded),
        ("Enrichment", "Dimensions profile pairs combined", report["dimensions_pairs"]),
        ("Identification", "Records after merge", report["merged_total"]),
        ("Screening", "Records before deduplication", report["merged_total"]),
        ("Screening", "Duplicates removed by DOI", report["removed_by_doi"]),
        ("Screening", "Duplicates removed by title/year", report["removed_by_title_year"]),
        ("Screening", "Duplicates removed by manual review", report["removed_by_review"]),
        ("Screening", "Excluded by time filter", report["excluded_by_time_filter"]),
        ("Screening", "Total records removed", total_removed),
        ("Included", "Final records", report["final_total"]),
    ]
    return pd.DataFrame(rows, columns=["Stage", "Measure", "Records"])


def prisma_text_report(report: dict) -> str:
    """Format the notebook's textual PRISMA-style reporting block."""
    excluded = report.get("excluded_by_time_filter", 0)
    total_loaded = sum(report["source_counts"].values())
    total_removed = report["removed_by_doi"] + report["removed_by_title_year"] + report["removed_by_review"] + excluded
    expected = report["merged_total"] - total_removed
    sanity = "Passed." if expected == report["final_total"] else "FAILED — counts require review."
    sources = "\n".join(f"Records identified from {source}: {count:,}"
                        for source, count in report["source_counts"].items())
    return f"""================================================
     BIBLIOMETRIC REPORTING (PRISMA Style)
================================================
1. IDENTIFICATION
------------------------------------------------
{sources}
Total records loaded:               {total_loaded:,}
Dimensions profile pairs combined:  {report["dimensions_pairs"]:,}
Total records after merge:          {report['merged_total']:,}

2. SCREENING (DEDUPLICATION + TIME FILTER)
------------------------------------------------
Total records before deduplication: {report['merged_total']:,}
Duplicates removed by DOI:          {report['removed_by_doi']:,}
Duplicates removed by Title/Year:   {report['removed_by_title_year']:,}
Duplicates removed by review:       {report['removed_by_review']:,}
Excluded by Time Filter:            {excluded:,}
------------------------------------------------
Total records removed:              {total_removed:,}

3. INCLUDED
------------------------------------------------
Final records in dataset:           {report['final_total']:,}
================================================
Sanity Check: {sanity}"""


def _match_import(import_plan, harmonized, report, warnings, duplicate_decisions):
    """Run the same enrichment and matching before preview or final ingestion."""
    from .linked_tables import source_identity

    merged = harmonized
    selected = import_plan["selected"]
    dimensions_report = pd.DataFrame()
    crosswalk = range(len(merged))
    if import_plan.get("combine_dimensions"):
        merged, crosswalk, dimensions_report = combine_dimensions(merged, selected)
        unmatched = int(dimensions_report["Status"].ne("Matched").sum())
        if unmatched:
            warnings.append(f"{unmatched:,} Dimensions rows had no complementary match. "
                            "They were retained for normal deduplication.")
    report["dimensions_pairs"] = len(crosswalk) - len(merged)
    report["merged_total"] = len(merged)
    final, duplicates, audit = deduplicate(
        merged, report, include_audit=True, fallback_identity=source_identity(selected, crosswalk),
        review_duplicates=True, duplicate_decisions=duplicate_decisions,
    )
    return final, duplicates, audit, crosswalk, dimensions_report


def inspect_duplicates(import_plan: dict) -> dict:
    """Preview potential pairs after automatic matching and before the year filter."""
    harmonized, report, warnings = harmonize(import_plan["selected"])
    _, _, audit, _, _ = _match_import(import_plan, harmonized, report, warnings, None)
    return audit["duplicate_review"]


def run_ingestion(scopus_files=None, wos_files=None, modes=None, config=None, include_archive=True,
                  *, files=None, import_plan=None, duplicate_decisions: Mapping[str, str] | None = None):
    """Use a reviewed collection, a single automatic upload or explicitly grouped source files."""
    if sum((files is not None, import_plan is not None, bool(scopus_files or wos_files or modes))) != 1:
        raise ValueError("Provide files, one reviewed import_plan, or source-specific inputs.")
    supplied_config = dict(config or {})
    allowed_config = {"enable_time_filter", "collection_year"}
    unknown = sorted(str(key) for key in set(supplied_config) - allowed_config)
    if unknown:
        raise ValueError(
            "Unknown ingestion configuration key(s): " + ", ".join(unknown)
        )
    config = {
        "enable_time_filter": DEFAULT_CONFIG["enable_time_filter"],
        "collection_year": DEFAULT_CONFIG["collection_year"],
        **supplied_config,
    }
    if files is not None:
        import_plan = review_imports(inspect_imports(files))
    elif import_plan is None:
        groups = {db: values for db, values in (("Scopus", scopus_files), ("WoS", wos_files)) if values}
        import_plan = plan_for_sources(groups, modes or {})
    warnings = list(import_plan["warnings"])
    selected = import_plan["selected"]
    harmonized, report, harmonization_warnings, preprocessing_audit = harmonize(selected, include_audit=True)
    warnings.extend(harmonization_warnings)
    from .linked_tables import linked_tables_for
    final, duplicate_doi_records, deduplication_audit, crosswalk, dimensions_report = _match_import(
        import_plan, harmonized, report, warnings, duplicate_decisions,
    )
    manual = deduplication_audit.pop("duplicate_review")
    if manual["warning"]:
        warnings.append(manual["warning"])
    if not manual["pairs"].empty and duplicate_decisions is None:
        warnings.append(f'{len(manual["pairs"]):,} potential duplicate pairs were left separate '
                        'without a review decision. See potential_duplicates.csv.')
    row_ids = deduplication_audit.pop("row_ids")
    if report["ambiguous_title_year_records"]:
        warnings.append(
            f'{report["ambiguous_title_year_records"]:,} records without a DOI matched more than one '
            'DOI by title and year. No DOI was assigned automatically. See title_year_review.csv.'
        )
    if not dimensions_report.empty:
        dimensions_report["Chronotome_ID"] = [row_ids[i - 1] for i in dimensions_report["Enriched row"]]
    records_before_time_filter = len(final)
    undated = int(final["Publication Year"].isna().sum())
    if config["enable_time_filter"] and 0 < undated < len(final):
        warnings.append(f"The year filter also excludes {undated:,} papers without a usable publication year.")
    final = apply_time_filter(final, config["enable_time_filter"], config["collection_year"], report)
    if final.empty:
        raise ValueError("No records remain. Disable the collection-year filter or check publication years.")
    coverage = metadata_coverage(harmonized, final, selected, row_ids=row_ids, crosswalk=crosswalk)
    linked_tables = linked_tables_for(selected, crosswalk, row_ids, final, harmonized=harmonized)
    del harmonized
    readiness = dataset_readiness(final, linked_tables)
    table = prisma_table(report)
    text_report = prisma_text_report(report)
    final_years = pd.to_numeric(final["Publication Year"], errors="coerce").dropna()
    cutoff = int(config["collection_year"] or datetime.now().year) if config["enable_time_filter"] else None
    temporal_audit = pd.DataFrame([
        ("Time filter", "Enabled" if config["enable_time_filter"] else "Disabled"),
        ("Cutoff source", "Manual input" if config["enable_time_filter"] and config["collection_year"] else
         ("Current system year" if config["enable_time_filter"] else "Not applicable")),
        ("Cutoff rule", f"Keep Publication Year < {cutoff}" if cutoff else "Keep all publication years"),
        ("Records before time filter", records_before_time_filter),
        ("Records excluded", report["excluded_by_time_filter"]),
        ("Final year range", f"{int(final_years.min())}–{int(final_years.max())}" if not final_years.empty else "Not available"),
        ("Final records", len(final)),
    ], columns=["Temporal delimitation measure", "Value"])
    files = {
        "import_manifest.csv": dataframe_csv(import_plan["manifest"]),
        "dataset_readiness.csv": dataframe_csv(readiness),
        "dataset_readiness.xlsx": dataframe_excel(readiness, "Dataset readiness"),
        **coverage_exports(coverage),
        "merged_bibliometric_dataset.csv": dataframe_csv(final),
        "merged_bibliometric_dataset.xlsx": dataframe_excel(final, "Merged deduplicated"),
        "prisma_reporting_counts.csv": dataframe_csv(table),
        "preprocessing_source_audit.csv": dataframe_csv(preprocessing_audit["source_summary"]),
        "preprocessing_source_file_audit.csv": dataframe_csv(preprocessing_audit["source_files"]),
        "schema_mapping_audit.csv": dataframe_csv(preprocessing_audit["schema_mapping"]),
        "author_name_source_audit.csv": dataframe_csv(deduplication_audit["author_name_sources"]),
        "deduplication_audit.csv": dataframe_csv(deduplication_audit["summary"]),
        "deduplication_enrichment_by_column.csv": dataframe_csv(
            deduplication_audit["enrichment_by_column"]
        ),
        "deduplication_provenance_combinations.csv": dataframe_csv(
            deduplication_audit["provenance_combinations"]
        ),
        "deduplication_rules.csv": dataframe_csv(deduplication_audit["rules"]),
        "temporal_delimitation_audit.csv": dataframe_csv(temporal_audit),
        "prisma_text_report.txt": text_report.encode("utf-8"),
    }
    if not dimensions_report.empty:
        files["dimensions_enrichment.csv"] = dataframe_csv(dimensions_report)
    for name, table_data in linked_tables.items():
        if not table_data.empty:
            files[f"linked_tables/{name}.csv"] = dataframe_csv(table_data)
    if not duplicate_doi_records.empty:
        files["duplicate_doi_records_review.csv"] = dataframe_csv(duplicate_doi_records)
    if not deduplication_audit["title_year_review"].empty:
        files["title_year_review.csv"] = dataframe_csv(deduplication_audit["title_year_review"])
    if not manual["pairs"].empty:
        files["potential_duplicates.csv"] = dataframe_csv(review_table(manual))
    if not import_plan["overlaps"].empty:
        files["import_overlap.csv"] = dataframe_csv(import_plan["overlaps"])
    offset = 0
    for item in selected:
        additional = [col for col in item["frame"] if col not in item["mapping"]]
        if additional:
            # Keep source record order and a join key for reviewing extra identifiers/metadata.
            raw = item["frame"]
            keys = [col for col, target in item["mapping"].items() if target in {"Title", "DOI", "Publication Year"}]
            extra = raw[keys + additional].copy(deep=False)
            if "Chronotome_ID" in extra:
                label = "Uploaded Chronotome_ID"
                while label in extra:
                    label = "Uploaded " + label
                extra.rename(columns={"Chronotome_ID": label}, inplace=True)
            extra.insert(0, "Chronotome_ID", [row_ids[crosswalk[offset + i]] for i in range(len(raw))])
            files[f"additional_fields/{item['id']}.csv"] = dataframe_csv(extra)
        offset += len(item["frame"])
    public_verifications = {}
    for source in dict.fromkeys(item["database"] for item in selected):
        parts = [item for item in selected if item["database"] == source]
        stitch = len(parts) > 1 and all(
            set(item["frame"]) == set(parts[0]["frame"]) for item in parts[1:]
        )
        verification = source_verification(import_plan, source, include_raw=stitch)
        public_verifications[source] = {
            key: verification[key] for key in ("files", "summary", "warnings")
        }
        if stitch:
            safe = source.lower()
            files[f"stitched_{safe}_export.csv"] = dataframe_csv(verification["combined"])
            files[f"stitched_{safe}_export.xlsx"] = dataframe_excel(verification["combined"], f"Stitched {source}")
        elif len(parts) > 1:
            warnings.append(f"{source} files have different columns. They were harmonized individually; "
                            "no combined raw export was created.")
        del verification
    input_records_by_database = report["source_counts"]
    input_records_by_source_file: dict[str, dict[str, int]] = {}
    for row in preprocessing_audit["source_files"].to_dict("records"):
        database_files = input_records_by_source_file.setdefault(str(row["Database"]), {})
        key = str(row["Source File"])
        database_files[key] = database_files.get(key, 0) + int(row["Input records"])
    metadata = {
        "input_records_by_database": input_records_by_database,
        "collection": import_plan["collection"],
        "dimensions_pairs": report["dimensions_pairs"],
        "linked_table_counts": {name: len(df) for name, df in linked_tables.items()},
        "coverage_records": coverage.attrs["records"],
        "coverage_percentages": json.loads(coverage.to_json(orient="split")),
        "readiness": readiness.to_dict("records"),
        "input_records_by_source_file": input_records_by_source_file,
        "duplicate_groups_fused": int(report.get("duplicate_groups_fused", 0)),
        "cross_database_duplicate_groups": int(report.get("cross_database_duplicate_groups", 0)),
        "records_with_multiple_databases": int(report.get("records_with_multiple_databases", 0)),
        "records_with_multiple_source_files": int(report.get("records_with_multiple_source_files", 0)),
        "doi_based_fusion_groups": int(report.get("doi_based_fusion_groups", 0)),
        "title_year_based_fusion_groups": int(report.get("title_year_based_fusion_groups", 0)),
        "title_year_doi_matches": report["title_year_doi_matches"],
        "ambiguous_title_year_records": report["ambiguous_title_year_records"],
        "potential_duplicate_pairs": report["potential_duplicate_pairs"],
        "removed_by_review": report["removed_by_review"],
        "kept_separate": report["kept_separate"],
        "doi_values_changed_by_normalization": int(report.get("doi_values_changed_by_normalization", 0)),
        "no_doi_complete_title_year": int(report.get("no_doi_complete_title_year", 0)),
        "retained_missing_title": int(report.get("retained_missing_title", 0)),
        "retained_missing_year": int(report.get("retained_missing_year", 0)),
        "retained_missing_title_and_year": int(report.get("retained_missing_title_and_year", 0)),
        "author_name_sources": deduplication_audit["author_name_sources"].iloc[0].to_dict(),
        "final_provenance_combinations": deduplication_audit["provenance_combinations"].to_dict("records"),
    }
    files["project.json"] = project_descriptor(final, linked_tables, metadata, config, csv_exports=files)
    _attach_archive(files, "chronotome_ingestion_outputs.zip", include_archive)
    return {
        "import_manifest": import_plan["manifest"], "readiness": readiness, "metadata_coverage": coverage,
        "limitations": limitations(readiness),
        "linked_tables": linked_tables, "dimensions_enrichment": dimensions_report,
        "overlaps": import_plan["overlaps"],
        "processed_data": final, "duplicate_doi_records": duplicate_doi_records, "prisma": report,
        "prisma_table": table, "prisma_text": text_report, "verifications": public_verifications,
        "preprocessing_audit": preprocessing_audit, "deduplication_audit": deduplication_audit,
        "duplicate_review": manual,
        "temporal_audit": temporal_audit,
        "warnings": list(dict.fromkeys(warnings)), "exports": files,
        "metadata": metadata, "config": config,
    }


def run_entity_resolution(
    data: pd.DataFrame,
    alias_json_file=None,
    include_archive=True,
    *,
    cleaning_decisions: tuple[CleaningDecision, ...] = (),
    joint_affiliation_credits: Mapping[str, Iterable[str]] | None = None,
):
    """Resolve entities and export records, counts and affiliation evidence.

    Joint-affiliation credits map exact cleaned addresses to reviewed additional
    names. They affect publication credit, not institutional network eligibility.
    """
    resolved = apply_cleaning_decisions(
        resolve_entities(
            data, alias_json_file=alias_json_file, joint_affiliation_credits=joint_affiliation_credits,
        ),
        cleaning_decisions,
    )
    files = {
        "exploded_affiliations_list.csv": dataframe_csv(resolved["affiliations"]),
        "exploded_affiliations_list.xlsx": dataframe_excel(resolved["affiliations"], "Affiliations"),
        "final_article_summary_with_countries.csv": dataframe_csv(resolved["article_summary"]),
        "final_article_summary_with_countries.xlsx": dataframe_excel(resolved["article_summary"], "Article summary"),
        "entity_resolution_summary.csv": dataframe_csv(resolved["audit"]["summary"]),
        "institution_alias_map_summary.csv": dataframe_csv(pd.DataFrame(
            resolved["alias_info"]["summary"].items(), columns=["Alias-map measure", "Value"]
        )),
        "institution_alias_mappings.csv": dataframe_csv(resolved["audit"]["aliases"]),
        "abbreviation_expansions.csv": dataframe_csv(resolved["audit"]["abbreviations"]),
        "unresolved_country_fragments.csv": dataframe_csv(resolved["audit"]["unresolved_countries"]),
        "active_institutions.json": resolved["alias_info"]["content"],
    }
    for name, table in (
        ("institution_frequencies.csv", resolved["audit"]["institution_frequencies"]),
        ("country_frequencies.csv", resolved["audit"]["country_frequencies"]),
        ("unresolved_institutions.csv", resolved["audit"]["unresolved_institutions"]),
        ("multiple_named_institutions.csv", resolved["audit"]["multiple_named_institutions"]),
        ("combined_affiliation_review.csv", resolved["audit"]["combined_affiliation_review"]),
        ("alias_collisions.csv", resolved["alias_info"]["collisions"]),
        ("backup_canonicals_ignored.csv", resolved["alias_info"]["backup_ignored"]),
        ("complex_pattern_matches.csv", resolved["audit"]["complex_patterns"]),
    ):
        if not table.empty:
            files[name] = dataframe_csv(table)
    if not resolved["cleaning_decisions"].empty:
        files["cleaning_decisions.json"] = serialize_cleaning_decisions(resolved["cleaning_decisions"])
    if "Chronotome_ID" in data:
        authors = pd.DataFrame({
            "Chronotome_ID": data["Chronotome_ID"].array,
            "Original names": select_author_text(data).array,
            "Reviewed names": select_author_text(resolved["article_summary"]).array,
        })
        files["resolved_authors.csv"] = dataframe_csv(authors)
        if not resolved["publication_decisions"].empty:
            files["publication_cleaning_decisions.csv"] = dataframe_csv(resolved["publication_decisions"])
    _attach_archive(files, "chronotome_entity_resolution_outputs.zip", include_archive)
    readiness = dataset_readiness(resolved["article_summary"])
    return {**resolved, "readiness": readiness, "limitations": limitations(readiness), "exports": files}


def run_corpus_bibliometrics(
    data: pd.DataFrame, cutoff_year=None, top_n=10, min_source_papers=5,
    max_source_title_length=30, include_archive=True,
):
    """Run notebook-faithful corpus, MNCS, typology, author, and trend analyses."""
    result = run_descriptive_bibliometrics(
        data, cutoff_year=cutoff_year, top_n=top_n,
        min_source_papers=min_source_papers,
        max_source_title_length=max_source_title_length,
    )
    files: dict[str, bytes] = {
        "Results/bibliometric_dataset_with_mncs.csv": dataframe_csv(result["data"]),
        "Results/bibliometric_dataset_with_mncs.xlsx": dataframe_excel(result["data"], "Dataset with MNCS"),
    }
    for name, table in result["tables"].items():
        if isinstance(table, pd.DataFrame) and not table.empty:
            files[f"Results/{name}.csv"] = dataframe_csv(table)
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, table in result["tables"].items():
            if isinstance(table, pd.DataFrame) and not table.empty:
                table.to_excel(writer, index=False, sheet_name=name[:31])
    files["Results/descriptive_bibliometrics_tables.xlsx"] = workbook.getvalue()
    for name, figure in result["figures"].items():
        files[f"Plots/{name}.png"] = figure_png(figure, dpi=600)
        files[f"Plots/{name}.svg"] = figure_svg(figure)
        files[f"Plots/{name}.pdf"] = figure_pdf(figure)
    _attach_archive(files, "chronotome_corpus_bibliometrics_outputs.zip", include_archive)
    _release_result_figures(result)
    return {**result, "exports": files}


def run_geographic_bibliometrics(
    data: pd.DataFrame, collaboration_top_n=10, impact_top_n=15,
    min_papers=5, exclude_unknown=True, advanced_min_publications=5,
    citation_top_n=15, network_top_n=30, top_k_edges_per_node=5,
    network_layout_iterations=250, include_archive=True,
    *, include_outputs=True,
):
    """Run notebook Sections 17–18 and create publication-grade in-memory exports."""
    result = geographic_distribution_analysis(
        data,
        collaboration_top_n=collaboration_top_n,
        impact_top_n=impact_top_n,
        min_papers=min_papers,
        exclude_unknown=exclude_unknown,
        include_outputs=include_outputs,
    )
    if not include_outputs:
        return result
    advanced = advanced_country_analysis(
        result["data"], result["tables"]["country_collaboration_summary"],
        citation_top_n=citation_top_n,
        min_publications=advanced_min_publications,
        network_top_n=network_top_n,
        top_k_edges_per_node=top_k_edges_per_node,
        layout_iterations=network_layout_iterations,
    )
    result["tables"].update(advanced["tables"])
    result["figures"].update(advanced["figures"])
    result["warnings"] = list(dict.fromkeys(result["warnings"] + advanced["warnings"]))
    result["metadata"].update(advanced["metadata"])
    result["config"].update({
        "advanced_min_publications": int(advanced_min_publications),
        "citation_top_n": int(citation_top_n),
        "network_top_n": int(network_top_n),
        "top_k_edges_per_node": int(top_k_edges_per_node),
        "network_layout_iterations": int(network_layout_iterations),
    })
    result["network"] = advanced["network"]
    result["network_subgraph"] = advanced["network_subgraph"]
    files: dict[str, bytes] = {
        "Results/article_summary_with_country_classification.csv": dataframe_csv(result["data"]),
        "Results/article_summary_with_country_classification.xlsx": dataframe_excel(
            result["data"], "Country classification"
        ),
        "Results/exploded_country_appearances.csv": dataframe_csv(result["exploded_countries"]),
    }
    for name, table in result["tables"].items():
        if isinstance(table, pd.DataFrame) and not table.empty:
            files[f"Results/{name}.csv"] = dataframe_csv(table)
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, table in result["tables"].items():
            if isinstance(table, pd.DataFrame) and not table.empty:
                table.to_excel(writer, index=False, sheet_name=name[:31])
    files["Results/geographic_distribution_tables.xlsx"] = workbook.getvalue()
    for name, figure in result["figures"].items():
        files[f"Plots/{name}.png"] = figure_png(figure, dpi=600)
        files[f"Plots/{name}.svg"] = figure_svg(figure)
        files[f"Plots/{name}.pdf"] = figure_pdf(figure)
    _attach_archive(files, "chronotome_geographic_distribution_outputs.zip", include_archive)
    _release_result_figures(result)
    return {**result, "exports": files}


def run_country_case_study(
    data: pd.DataFrame, exploded_countries: pd.DataFrame,
    country_stats: pd.DataFrame, country_name: str,
    affiliations: pd.DataFrame | None = None,
    *, include_archive=True,
):
    """Run notebook Sections 20–21 for one selected country and export all artifacts."""
    result = country_case_study_analysis(
        data, exploded_countries, country_stats, country_name, affiliations=affiliations,
    )
    safe_name = result["safe_country_name"]
    files: dict[str, bytes] = {
        f"Plots/{safe_name}_Deep_Dive_Analysis.png": figure_png(result["figure"], dpi=300),
        f"Plots/{safe_name}_Deep_Dive_Analysis.svg": figure_svg(result["figure"]),
        f"Plots/{safe_name}_Deep_Dive_Analysis.pdf": figure_pdf(result["figure"]),
        f"Results/{safe_name}_Statistical_Report.txt": result["report_text"].encode("utf-8"),
    }
    tables = {name: table for name, table in result["tables"].items() if not table.empty}
    for name, table in tables.items():
        files[f"Results/{safe_name}_{name}.csv"] = dataframe_csv(table)
    # Stream long paper lists and preserve titles starting with "=" as text.
    row_limit = 1_048_575
    if len(result["tables"]["country_publications"]) > row_limit:
        result["warnings"].append("The Excel paper list reached its row limit. The CSV contains every publication.")
    files[f"Results/{safe_name}_Country_Case_Study.xlsx"] = _regional_workbook(tables, max_rows=row_limit)
    _attach_archive(files, f"{safe_name}_Chronotome_Case_Study.zip", include_archive)
    _release_result_figures(result)
    return {**result, "exports": files}


def _run_country_profiles(selection, geographic, affiliations, run_stage):
    """Share country counts across reports; break ties as in the guided country selector."""
    from .regions import canonicalize_region_country

    countries = {}
    if geographic is not None:
        stats = geographic["tables"]["country_master_stats"]
        ranked = stats.sort_values(["Articles", "Country"], ascending=[False, True])
        countries = {canonicalize_region_country(country): country for country in ranked["Country"]}
        if selection == ("Top country",) and countries:
            selection = (next(iter(countries)),)
    for index, name in enumerate(selection, 1):
        country = countries.get(name)
        if country is None:
            run_stage(
                f"04_cases/{index:03d}", f"Country case study: {name}", run_country_case_study,
                unavailable="No matching affiliation countries were resolved.",
            )
            continue
        run_stage(
            f"04_cases/{index:03d}", f"Country case study: {country}", run_country_case_study,
            geographic["data"], geographic["exploded_countries"], stats, country,
            affiliations=affiliations, optional=True,
        )


def run_advanced_analyses(data: pd.DataFrame, analyses=None, include_archive=True,
                          include_dataset=True):
    """Run selected paper-ready advanced analyses and export only their artifacts."""
    result = run_advanced_bibliometric_analysis(data, analyses=analyses)
    files: dict[str, bytes] = {}
    if include_dataset:
        files.update({
            "Results/advanced_analysis_dataset.csv": dataframe_csv(result["data"]),
            "Results/advanced_analysis_dataset.xlsx": dataframe_excel(result["data"], "Advanced dataset"),
        })
    for name, table in result["tables"].items():
        if isinstance(table, pd.DataFrame) and not table.empty:
            files[f"Results/{name}.csv"] = dataframe_csv(table)
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, table in result["tables"].items():
            if isinstance(table, pd.DataFrame):
                table.to_excel(writer, index=False, sheet_name=name[:31])
    files["Results/advanced_bibliometric_tables.xlsx"] = workbook.getvalue()
    for name, figure in result["figures"].items():
        files[f"Plots/{name}.png"] = figure_png(figure, dpi=600)
        files[f"Plots/{name}.svg"] = figure_svg(figure)
        files[f"Plots/{name}.pdf"] = figure_pdf(figure)
    _attach_archive(files, "chronotome_advanced_analyses_outputs.zip", include_archive)
    _release_result_figures(result)
    return {**result, "exports": files}


def _thematic_exports(result: dict, archive_name: str, workbook_name: str,
                      include_archive=True, include_dataset=True) -> dict:
    """Create consistent CSV/XLSX/SVG/PNG/PDF outputs for one thematic stage."""
    files: dict[str, bytes] = {}
    if "lexical_settings" in result:
        files["Results/lexical_settings.json"] = json.dumps(
            result["lexical_settings"], ensure_ascii=False, indent=2,
        ).encode("utf-8")
    if include_dataset and isinstance(result.get("data"), pd.DataFrame):
        files["Results/thematic_analysis_dataset.csv"] = dataframe_csv(result["data"])
        files["Results/thematic_analysis_dataset.xlsx"] = dataframe_excel(result["data"], "Thematic dataset")
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        wrote = False
        for name, table in result.get("tables", {}).items():
            if isinstance(table, pd.DataFrame) and (not table.empty or name.startswith("query_sensitivity_")):
                files[f"Results/{name}.csv"] = dataframe_csv(table)
                table.to_excel(writer, index=False, sheet_name=name[:31])
                wrote = True
        if not wrote:
            pd.DataFrame({"Status": ["No non-empty tables were generated"]}).to_excel(
                writer, index=False, sheet_name="Status"
            )
    files[f"Results/{workbook_name}"] = workbook.getvalue()
    for name, figure in result.get("figures", {}).items():
        files[f"Plots/{name}.png"] = figure_png(figure, dpi=600)
        files[f"Plots/{name}.svg"] = figure_svg(figure)
        files[f"Plots/{name}.pdf"] = figure_pdf(figure)
    _attach_archive(files, archive_name, include_archive)
    _release_result_figures(result)
    return {**result, "exports": files}


def run_thematic_preprocessing(data: pd.DataFrame, search_string: str, noise_lists: dict,
                               blocklist: set[str], min_df=None, max_df=0.90, include_archive=True,
                               include_dataset=True, *, term_merges: Mapping[str, str] | None = None,
                               variant_candidates: pd.DataFrame | None = None, include_outputs=True,
                               ngram_mode="source_adjacent", query_mode="exact_phrase",
                               protected_phrases=(), ranking="term_frequency", thesaurus=None,
                               compare_query=False, need_vocabulary=False,
                               vocabulary_sources=None, linked_tables=None):
    """Merge detected pairs by default; an explicit mapping replaces that selection.

    An empty mapping opts out of all detected merges. The guided review can
    pass suggest_term_variants(data) from the same unchanged input to avoid
    scanning the original text again.
    """
    texts = vocabulary_frame(data, linked_tables, vocabulary_sources)
    if compare_query:
        if not include_outputs or not search_string.strip() or query_mode == "off":
            raise ValueError("Query comparison needs a lexical report, a retrieval query and an exclusion mode.")
        if variant_candidates is None:
            from .term_variants import suggest_term_variants
            variant_candidates = suggest_term_variants(texts)
    options = dict(text_input=texts, prose_sources=quoted_prose_sources(linked_tables),
                   min_df=min_df, max_df=max_df, term_merges=term_merges, variant_candidates=variant_candidates,
                   ngram_mode=ngram_mode, protected_phrases=protected_phrases, ranking=ranking, thesaurus=thesaurus)
    result = thematic_preprocessing(data, search_string, noise_lists, blocklist, query_mode=query_mode,
                                    include_outputs=include_outputs, need_vocabulary=need_vocabulary, **options)
    result["lexical_settings"]["query_sensitivity"] = bool(compare_query)
    result["lexical_settings"]["vocabulary_sources"] = normalize_vocabulary_sources(vocabulary_sources)
    if not include_outputs:
        return result
    if compare_query:
        from .query_sensitivity import query_sensitivity_tables
        baseline = thematic_preprocessing(data, "", noise_lists, blocklist, query_mode="off",
                                         make_figures=False, **options)
        result["tables"].update(query_sensitivity_tables(baseline, result))
        del baseline
    return _thematic_exports(
        result, "chronotome_thematic_preprocessing_outputs.zip", "thematic_preprocessing_tables.xlsx",
        include_archive, include_dataset,
    )


def run_topic_model_evaluation(data: pd.DataFrame, k_values, min_df=2, max_df=0.95, max_iter=500,
                               include_archive=True, include_dataset=True, *, include_outputs=True):
    result = topic_model_evaluation(data, k_values, min_df=min_df, max_df=max_df, max_iter=max_iter,
                                    include_outputs=include_outputs)
    if not include_outputs:
        return result
    return _thematic_exports(
        result, "chronotome_topic_evaluation_outputs.zip", "topic_evaluation_tables.xlsx",
        include_archive, include_dataset,
    )


def run_final_topic_models(data: pd.DataFrame, lda_k: int, nmf_k: int, bin_duration=5,
                           top_words=15, min_df=2, max_df=0.95, include_archive=True, *,
                           include_outputs=True, include_agreement=False):
    result = final_topic_models(
        data, lda_k, nmf_k, bin_duration=bin_duration, top_words=top_words,
        min_df=min_df, max_df=max_df, include_outputs=include_outputs, include_agreement=include_agreement,
    )
    if not include_outputs:
        return result
    return _thematic_exports(result, "chronotome_final_topic_models_outputs.zip", "final_topic_model_tables.xlsx", include_archive)


def run_advanced_thematic_analysis(data: pd.DataFrame, cooccurrence_threshold=0.1,
                                   min_country_documents=10, top_countries=20, include_archive=True,
                                   include_dataset=True, *, cooccurrence_model="LDA"):
    """Choose the model for topic intersections only; other indicators use LDA."""
    result = advanced_thematic_analysis(
        data, cooccurrence_threshold=cooccurrence_threshold,
        min_country_documents=min_country_documents, top_countries=top_countries,
        cooccurrence_model=cooccurrence_model,
    )
    return _thematic_exports(
        result, "chronotome_advanced_thematic_outputs.zip", "advanced_thematic_tables.xlsx",
        include_archive, include_dataset,
    )


def _graphml_bytes(graph) -> bytes:
    """Serialize a NetworkX graph without touching the filesystem."""
    return "\n".join(nx.generate_graphml(graph)).encode("utf-8")


def _institutional_exports(result: dict, archive_name: str, include_archive=True,
                           include_dataset=True) -> dict:
    """Create notebook filenames plus CSV/XLSX/GraphML and vector figure formats."""
    analysis_name = result["metadata"]["analysis_name"]
    top_n_plot = result["config"]["top_n_plot"]
    files: dict[str, bytes] = {
        f"Results/Top_Institutions_By_Publications_{analysis_name}.csv": dataframe_csv(
            result["tables"]["institution_ranking"]
        ),
        f"Results/Top_Institutions_By_Publications_{analysis_name}.xlsx": dataframe_excel(
            result["tables"]["institution_ranking"], "Institution ranking"
        ),
        f"Results/Institution_Collaboration_Counts_{analysis_name}.csv": dataframe_csv(
            result["tables"]["collaboration_counts"]
        ),
        f"Results/network_data_{analysis_name}.graphml": _graphml_bytes(result["full_graph"]),
        f"Results/network_data_{analysis_name}_nodes.csv": dataframe_csv(result["tables"]["network_nodes"]),
        f"Results/network_data_{analysis_name}_edges.csv": dataframe_csv(result["tables"]["network_edges"]),
        "Results/Analysis_Summary_Report.xlsx": dataframe_excel(
            result["tables"]["analysis_summary"], "Analysis summary"
        ),
    }
    if include_dataset:
        files.update({
            "Results/article_summary_with_country_classification.csv": dataframe_csv(result["prepared_data"]),
            "Results/article_summary_with_country_classification.xlsx": dataframe_excel(
                result["prepared_data"], "Geographic handoff"
            ),
        })
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, table in result["tables"].items():
            if isinstance(table, pd.DataFrame):
                table.to_excel(writer, index=False, sheet_name=name[:31])
    files[f"Results/Institutional_Analysis_{analysis_name}.xlsx"] = workbook.getvalue()
    for name, figure in result["figures"].items():
        if figure is None:
            continue
        files[f"Plots/{name}.png"] = figure_png(figure, dpi=600)
        files[f"Plots/{name}.svg"] = figure_svg(figure)
        files[f"Plots/{name}.pdf"] = figure_pdf(figure)
    _attach_archive(files, archive_name, include_archive)
    _release_result_figures(result)
    return {**result, "exports": files}


def run_institutional_analysis(
    data: pd.DataFrame, analysis_name="Global_All", top_n_list=1000,
    top_n_plot=30, max_institutions_per_paper=50, include_archive=True,
    include_dataset=True,
):
    result = institutional_analysis(
        data, analysis_name=analysis_name, top_n_list=top_n_list,
        top_n_plot=top_n_plot,
        max_institutions_per_paper=max_institutions_per_paper,
    )
    return _institutional_exports(
        result, f"chronotome_institutional_{analysis_name}_outputs.zip",
        include_archive, include_dataset,
    )


def _regional_workbook(tables: Mapping[str, pd.DataFrame], max_rows: int) -> bytes:
    """Write large regional network tables without retaining Excel cells in memory."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell

    def values(sheet, row):
        for value in row:
            if isinstance(value, str):
                cell = WriteOnlyCell(sheet, value=value)
                cell.data_type = "s"  # Preserve institution names as text.
                yield cell
            else:
                yield None if pd.isna(value) else value

    workbook = Workbook(write_only=True)
    for name, table in tables.items():
        sheet = workbook.create_sheet(name[:31])
        sheet.freeze_panes = "A2"
        sheet.append(values(sheet, table.columns))
        for row in table.head(max_rows).itertuples(index=False, name=None):
            sheet.append(values(sheet, row))
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def run_regional_analysis(
    affiliations: pd.DataFrame,
    countries: Collection[str],
    *,
    region_label: str = "Custom region",
    region_definition: str = "",
    region_source_url: str = "",
    include_external: bool = False,
    publication_type: str = "All",
    article_country_counts: pd.Series | None = None,
    palette: str = "Research",
    min_shared_papers: int = 1,
    max_institutions_per_paper: int = 50,
    include_archive: bool = True,
) -> dict:
    """Build and export a research network for selected affiliation locations."""
    from .regional_bibliometrics import regional_analysis
    from .regional_figures import regional_figures

    result = regional_analysis(
        affiliations,
        countries,
        include_external=include_external,
        publication_type=publication_type,
        article_country_counts=article_country_counts,
        min_shared_papers=min_shared_papers,
        max_institutions_per_paper=max_institutions_per_paper,
    )
    metadata = result["metadata"]
    metadata.update(
        region_label=region_label, region_definition=region_definition,
        region_source_url=region_source_url, palette=palette,
    )
    tables = result["tables"]
    tables["region_members"] = pd.DataFrame({"Country": sorted(metadata["countries"])})
    tables["region_settings"] = pd.DataFrame([
        ("Region", region_label),
        ("Definition", region_definition or "Custom country selection"),
        ("Membership source", region_source_url),
        ("Publication scope", publication_type),
        ("Map palette", palette),
        ("Includes external partners", include_external),
        ("Minimum papers per link", min_shared_papers),
        ("Maximum institutions per paper for network edges", max_institutions_per_paper),
        ("Interpretation", "Links count publications listing both resolved institutional affiliations."),
    ], columns=["Setting", "Value"])
    excel_limit = 1_048_575  # One extra row is reserved for the sheet header.
    if any(len(table) > excel_limit for table in tables.values()):
        result["warnings"].append("Some Excel sheets reached the row limit. The CSV files contain all rows.")
    exports = {f"Results/{name}.csv": dataframe_csv(table) for name, table in tables.items()}
    exports["Results/regional_analysis_tables.xlsx"] = _regional_workbook(tables, excel_limit)
    exports["Results/regional_network.graphml"] = _graphml_bytes(result["graph"])
    result["figures"] = regional_figures(result, region_label, palette=palette)
    try:
        for name, figure in result["figures"].items():
            exports[f"Plots/{name}.png"] = figure_png(figure, dpi=600)
            exports[f"Plots/{name}.svg"] = figure_svg(figure)
            exports[f"Plots/{name}.pdf"] = figure_pdf(figure)
        _attach_archive(exports, "chronotome_regional_analysis.zip", include_archive)
    finally:
        _release_result_figures(result)
    return {**result, "exports": exports}


def run_topic_institutional_analysis(
    data: pd.DataFrame, topic, top_n_list=1000, top_n_plot=25,
    max_institutions_per_paper=50, include_archive=True, include_dataset=True,
):
    if "Dominant_Topic" not in data.columns:
        raise ValueError("Run the final LDA topic model before topic-level institutional analysis.")
    # CSV readers can infer floats for IDs in a column with missing assignments.
    topic_ids = pd.to_numeric(data["Dominant_Topic"], errors="coerce")
    selected_topic = pd.to_numeric(topic, errors="coerce")
    topic_frame = data.loc[topic_ids.eq(selected_topic).fillna(False)].copy()
    if topic_frame.empty:
        raise ValueError(f"Topic {topic} has no articles.")
    safe_topic = str(topic).replace(".", "_")
    result = institutional_analysis(
        topic_frame, analysis_name="Global_All", output_name=f"Topic_{safe_topic}",
        top_n_list=top_n_list, top_n_plot=top_n_plot,
        max_institutions_per_paper=max_institutions_per_paper,
    )
    result["metadata"]["topic"] = topic
    return _institutional_exports(
        result, f"chronotome_institutional_Topic_{safe_topic}_outputs.zip",
        include_archive, include_dataset,
    )


def run_institutional_community_visualization(
    institutional_result: dict, top_n_to_plot: int | None = None, include_archive=True,
):
    """Generate and export the selected network's advanced community figure."""
    result = institutional_community_visualization(
        institutional_result, top_n_to_plot=top_n_to_plot,
    )
    basename = result["basename"]
    files: dict[str, bytes] = {
        f"Plots/{basename}.png": figure_png(result["figure"], dpi=600),
        f"Plots/{basename}.svg": figure_svg(result["figure"]),
        f"Plots/{basename}.pdf": figure_pdf(result["figure"]),
    }
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, table in result["tables"].items():
            files[f"Results/{name}_{result['metadata']['network_type']}.csv"] = dataframe_csv(table)
            table.to_excel(writer, index=False, sheet_name=name[:31])
    files[f"Results/Institutional_Communities_{result['metadata']['network_type']}.xlsx"] = workbook.getvalue()
    _attach_archive(
        files,
        f"chronotome_institutional_communities_{result['metadata']['network_type']}.zip",
        include_archive,
    )
    _release_result_figures(result)
    return {**result, "exports": files}


@raster_export_policy(max_dpi=300, max_side_px=4800)
def run_chronotome(
    *,
    scopus_files=None,
    wos_files=None,
    modes=None,
    config: Mapping[str, object] | None = None,
    ingestion_result: dict | None = None,
    files=None,
    import_plan: dict | None = None,
    duplicate_decisions: Mapping[str, str] | None = None,
    progress_callback=None,
):
    """Run the selected Chronotome analyses and their prerequisites.

    Guided pages call the same stage functions used here. The returned mapping
    contains the final enriched corpus, compact stage summaries, a manifest,
    warnings, downloadable workflow artifacts, metadata, and resolved config.
    """
    config = resolve_config(config)
    if ingestion_result is not None and duplicate_decisions is not None:
        raise ValueError("Apply duplicate decisions to the original exports, not a completed ingestion.")
    if ingestion_result is not None and any(x is not None for x in (files, import_plan, scopus_files, wos_files)):
        raise ValueError("Use either the completed ingestion or new inputs, not both.")
    plan = workflow_plan(config)
    network_views = config["run_network_backbone"] or config["run_time_machine"]
    stage_summaries: dict[str, dict] = {}
    manifest_rows: list[dict] = []
    warnings: list[str] = []
    archive_buffer = io.BytesIO()
    archive = zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED)
    included_files = 0

    def notify(stage: str, state: str, detail: str = ""):
        if progress_callback is not None:
            progress_callback(stage, state, detail)

    def record(stage_key: str, label: str, result: dict | None, status="Complete", detail=""):
        nonlocal included_files
        stage_warnings = result.get("warnings", []) if result else []
        warnings.extend(stage_warnings)
        documents = ""
        if result:
            for data_key in ("data", "processed_data", "article_summary"):
                if isinstance(result.get(data_key), pd.DataFrame):
                    documents = len(result[data_key])
                    break
            if documents == "":
                metadata = result.get("metadata", {})
                documents = metadata.get("n_documents", metadata.get("regional_papers", metadata.get("unique_papers", "")))
        if result is not None:
            for path, content in result.get("exports", {}).items():
                if path.lower().endswith(".zip"):
                    continue
                archive.writestr(f"{stage_key}/{path.lstrip('/')}", content)
                included_files += 1
            figures = list(result.get("figures", {}).values())
            if network_views and result.get("map_edges"):
                # Retain just this map's vector artists until its overlays have been drawn.
                result["map_figure"] = next((
                    fig for name, fig in result.get("figures", {}).items()
                    if name.startswith("Collaboration_Network_Top_") or name == "regional_collaboration_network"
                ), None)
            if result.get("figure") is not None:
                figures.append(result["figure"])
            release_figures(figures)
            # The master archive now owns serialized artifacts. Keeping each
            # stage's bytes and plot objects would multiply session memory.
            result.pop("exports", None)
            result.pop("figures", None)
            result.pop("figure", None)
        rss = round(_rss_megabytes(), 1)
        stage_summaries[stage_key] = {
            "label": label, "status": status, "documents": documents,
            "warnings": len(stage_warnings), "rss_mb": rss,
        }
        manifest_rows.append({
            "Stage": label, "Status": status, "Documents": documents,
            "Warnings": len(stage_warnings), "RSS after stage (MB)": rss,
            "Detail": detail,
        })
        gc.collect()

    def run_stage(key, label, stage, *args, unavailable="", optional=False, detail="", **kwargs):
        """Record one selected stage, without retaining its serialized artifacts."""
        if not unavailable:
            notify(label, "running")
            try:
                result = stage(*args, include_archive=False, **kwargs)
            except ValueError as exc:
                if not optional:
                    raise
                unavailable = str(exc)
            else:
                record(key, label, result, detail=detail)
                notify(label, "complete", detail)
                return result
        warnings.append(f"{label} skipped: {unavailable}")
        record(key, label, None, status="Skipped", detail=unavailable)
        notify(label, "skipped", unavailable)
        return None

    def run_network_views(key, scope, result, affiliations=None):
        if not network_views:
            return
        from .batch_network import run_backbone_report, run_time_machine

        if config["run_network_backbone"]:
            run_stage(
                f"{key}/backbone", f"Network backbone: {scope}", run_backbone_report, result,
                method=config["backbone_method"], alpha=config["backbone_alpha"],
                top_n=config["backbone_top_n"], optional=True,
            )
        if config["run_time_machine"]:
            run_stage(
                f"{key}/time_machine", f"Time Machine: {scope}", run_time_machine, result,
                affiliations=affiliations, periods=config["time_machine_periods"], optional=True,
            )
        if result is not None:
            result.pop("map_figure", None)

    def discovery(name, papers, *, ingestion=None, resolution=None, unavailable=""):
        run_stage(
            f"50_discovery/{name}", DISCOVERY_REPORTS[name], run_discovery_report, name, papers,
            settings=config["discovery_settings"].get(name), ingestion=ingestion, resolution=resolution,
            max_institutions_per_paper=int(config["max_institutions_per_paper"]),
            optional=True, unavailable=unavailable,
        )

    notify("Data ingestion", "running")
    if ingestion_result is None:
        ingestion = run_ingestion(
            scopus_files=scopus_files, wos_files=wos_files, modes=modes, files=files, import_plan=import_plan,
            duplicate_decisions=duplicate_decisions,
            config={
                "enable_time_filter": bool(config["enable_time_filter"]),
                "collection_year": config["collection_year"],
            },
            include_archive=False,
        )
    else:
        # Never mutate a guided-page result supplied from session state.
        ingestion = {**ingestion_result, "exports": dict(ingestion_result.get("exports", {}))}
    del import_plan
    ingestion_data = ingestion["processed_data"]
    citation_source = config["citation_source"]
    observations = ingestion.get("linked_tables", {}).get("citation_observations")
    comparison_summary = []
    if citation_source == "comparison":
        comparison, summary = compare_citation_sources(ingestion_data, observations)
        comparison_summary = summary.to_dict("records")
        ingestion.setdefault("exports", {}).update(comparison_exports(comparison, summary))
        del comparison, summary
    # Keep ingestion exports as the immutable bibliographic record. Projection
    # happens before entity resolution so every selected analysis sees it.
    ingestion_data = citation_view(ingestion_data, observations, citation_source)
    del observations
    vocabulary_tables = {key: value for key, value in ingestion.get("linked_tables", {}).items()
                         if key in {"keywords", "classifications"} and config["thematic_vocabulary_sources"]}
    if plan.thematic:
        # Retain only quoted source values needed to trace mixed-source prose.
        linked = ingestion.get("linked_tables", {})
        if "source_metadata" in linked and "provenance" in linked:
            records = linked["source_metadata"]
            fields = ["Title", "Abstract"]
            quoted = records["Title"].astype("string").str.contains('"', regex=False, na=False)
            quoted |= records["Abstract"].astype("string").str.contains('"', regex=False, na=False)
            if quoted.any():
                vocabulary_tables["source_metadata"] = records.loc[quoted, ["Chronotome_ID", "File ID", *fields]]
                vocabulary_tables["provenance"] = linked["provenance"][["File ID", "Database"]].drop_duplicates()
            del records, quoted
        del linked
    ingestion_documents = len(ingestion_data)
    record("01_ingestion", "Data ingestion", ingestion, detail=f"Citations: {SOURCE_LABELS[citation_source]}")
    notify("Data ingestion", "complete", f"{ingestion_documents:,} records")
    ingestion_metadata = dict(ingestion.get("metadata", {}))
    # Only the source and classification reports need original linked metadata.
    source_reports = ("database_sensitivity", "diversity")
    linked_ingestion = {}
    if any(name in config["discovery_reports"] for name in source_reports):
        linked_ingestion = {"linked_tables": {
            key: table for key, table in ingestion.get("linked_tables", {}).items()
            if (key == "classifications" and "diversity" in config["discovery_reports"])
            or (key in ("source_metadata", "citation_observations", "provenance")
                and "database_sensitivity" in config["discovery_reports"])
        }}
    del ingestion
    gc.collect()

    notify("Entity resolution", "running")
    entity = run_entity_resolution(ingestion_data, include_archive=False)
    del ingestion_data
    processed_data = entity["article_summary"]
    blocked = entity.get("limitations", {})
    report = entity.get("readiness")
    if report is not None:
        # References, funding and vocabularies may live only in linked tables;
        # do not drop those counts when refreshing resolved input coverage.
        original = {r["Analysis"]: r for r in ingestion_metadata.get("readiness", [])}
        linked_inputs = {"Bibliographic coupling", "Funding analysis", "Thematic text"}
        analysis_readiness = [
            original.get(r["Analysis"], r) if r["Analysis"] in linked_inputs else r
            for r in report.to_dict("records")
        ]
        entity["exports"]["analysis_readiness.csv"] = dataframe_csv(pd.DataFrame(analysis_readiness))
    else:
        analysis_readiness = ingestion_metadata.get("readiness", [])
    record("02_entity_resolution", "Entity resolution", entity)
    notify("Entity resolution", "complete", f"{len(processed_data):,} articles")
    for name in source_reports:
        if name in config["discovery_reports"]:
            discovery(name, processed_data, ingestion=linked_ingestion, resolution=entity)
    del linked_ingestion

    case_affiliations = entity.get("affiliations") if config["country_case_studies"] else None

    # Run regions while the exploded affiliation table is still available.
    # Do not keep it alive throughout text modelling and unrelated analyses.
    if config["regional_networks"]:
        from .regions import REGION_PRESETS

        affiliations = entity["affiliations"]
        counts = processed_data.get("Country_Count")
        if counts is not None and "Article_Index" in processed_data:
            counts = pd.Series(counts.array, index=processed_data["Article_Index"], copy=False)
        del entity
        for region, scope in config["regional_networks"]:
            preset = REGION_PRESETS[region]
            region_key = f"40_regional/{region}/{scope}"
            regional = run_stage(
                region_key, f"Regional networks: {region} · {scope}",
                run_regional_analysis, affiliations, preset.countries,
                unavailable=blocked.get("Regional analysis", ""),
                region_label=region, region_definition=preset.description,
                region_source_url=preset.source_url, publication_type=scope,
                article_country_counts=counts,
                max_institutions_per_paper=int(config["max_institutions_per_paper"]),
                optional=True,
            )
            run_network_views(region_key, f"{region} · {scope}", regional, affiliations)
            del regional
        del counts, affiliations
    else:
        del entity

    if plan.corpus:
        corpus = run_stage(
            "03_corpus_and_production", "Corpus and production", run_corpus_bibliometrics,
            processed_data, cutoff_year=config["collection_year"], top_n=int(config["top_n"]),
            min_source_papers=int(config["min_source_papers"]),
            max_source_title_length=int(config["max_source_title_length"]),
        )
        processed_data = corpus["data"]
        del corpus

    if plan.geographic:
        no_countries = "Country_Count" in processed_data and not processed_data["Country_Count"].gt(0).any()
        geographic = run_stage(
            "04_geographic_analysis", "Countries & collaboration", run_geographic_bibliometrics,
            processed_data, min_papers=int(config["country_min_papers"]),
            advanced_min_publications=int(config["country_min_papers"]),
            include_outputs=config["run_geographic"],
            detail="" if config["run_geographic"] else "Country counts for the selected case studies only.",
            unavailable="No affiliation countries were resolved." if no_countries else "",
        )
        if geographic is not None:
            processed_data = geographic["data"]
        if config["country_case_studies"]:
            _run_country_profiles(config["country_case_studies"], geographic, case_affiliations, run_stage)
        del geographic
    del case_affiliations

    if config["advanced_analyses"]:
        # Source-impact measures need year-normalized citations, not corpus plots.
        if (set(config["advanced_analyses"]) & {"summary", "bradford", "hot", "landscape"}
                and not plan.corpus and not plan.geographic):
            processed_data, _, score_warnings = add_internal_mncs(processed_data)
            warnings.extend(score_warnings)
        available = tuple(name for name in config["advanced_analyses"] if f"advanced-{name}" not in blocked)
        for name in config["advanced_analyses"]:
            if name not in available:
                warnings.append(f"{ADVANCED_ANALYSES[name]} skipped: " + blocked[f"advanced-{name}"])
        run_stage(
            "05_advanced_evaluative", "Citation & source analyses", run_advanced_analyses,
            processed_data, analyses=available, include_dataset=False,
            unavailable="" if available else "No selected reports have the required metadata.",
            detail=", ".join(available),
        )

    thematic_input = None
    thematic_final_data = None
    lexical_vocab = None
    upstream_lexical_settings = None
    map_settings = {"term_source": "concepts", **(config["term_map_config"] or {})}
    lexical_map = config["run_term_map"] and map_settings["term_source"] in {"concepts", "lexical"}
    if plan.thematic:
        export_text = config["run_thematic_preprocessing"]
        text = run_stage(
            "06_thematic_preprocessing", "Thematic preprocessing", run_thematic_preprocessing,
            processed_data, config["thematic_search_string"], DEFAULT_NOISE_LISTS, DEFAULT_BLOCKLIST_PHRASES,
            min_df=config["thematic_min_df"], max_df=config["thematic_max_df"], include_outputs=export_text,
            vocabulary_sources=config["thematic_vocabulary_sources"], linked_tables=vocabulary_tables,
            **{name: config[f"thematic_{name}"] for name in (
                "ngram_mode", "protected_phrases", "query_mode", "ranking", "thesaurus", "compare_query")},
            need_vocabulary=lexical_map and not export_text,
            include_dataset=export_text and not plan.topics, optional=True,
            detail="" if export_text else "Required text preparation only; no n-gram reports or word clouds.",
        )
        if text is not None:
            thematic_input = text["data"]
            upstream_lexical_settings = text.get("lexical_settings")
            if lexical_map:
                frequency = text.get("tables", {}).get("combined_ngram_frequency")
                lexical_vocab = frequency["ngram"] if frequency is not None else text.get("lexical_vocabulary")
            if not plan.topics:
                processed_data = thematic_input
        del text

    del vocabulary_tables
    if plan.topics:
        export_models = config["run_topic_models"]
        model_detail = "" if export_models else "Required for topic assignments; no model reports."
        evaluation = run_stage(
            "07_topic_evaluation", "Automatic topic evaluation", run_topic_model_evaluation,
            thematic_input, config["topic_k_values"], min_df=int(config["topic_model_min_df"]),
            include_outputs=export_models, optional=True, detail=model_detail,
            unavailable="No preprocessed text is available." if thematic_input is None else "",
        )
        topic_counts = (evaluation["best_k"], evaluation["best_nmf_k"]) if evaluation is not None else (None, None)
        del evaluation
        model = run_stage(
            "08_final_topic_models", "Final LDA/NMF topic models", run_final_topic_models,
            thematic_input, *topic_counts, bin_duration=int(config["topic_bin_duration"]),
            min_df=int(config["topic_model_min_df"]), include_outputs=export_models, optional=True,
            include_agreement=config["run_topic_agreement"],
            detail=f"LDA k={topic_counts[0]}; NMF k={topic_counts[1]}. {model_detail}".rstrip(),
            unavailable="Topic evaluation did not produce model sizes." if topic_counts[0] is None else "",
        )
        if model is not None:
            thematic_final_data = processed_data = model["data"]
            thematic_input = None
        if config["run_topic_agreement"]:
            from .batch_agreement import run_topic_agreement

            run_stage(
                "08_topic_agreement", "LDA and NMF topic agreement", run_topic_agreement, model,
                optional=True, unavailable="No fitted topics are available." if model is None else "",
            )
        del model

    if config["run_advanced_thematic"]:
        run_stage(
            "09_advanced_thematic", "Advanced thematic analyses", run_advanced_thematic_analysis,
            thematic_final_data, include_dataset=False, optional=True,
            cooccurrence_model=config["topic_cooccurrence_model"],
            cooccurrence_threshold=config["topic_cooccurrence_threshold"],
            detail=f"{config['topic_cooccurrence_model']} co-occurrence above {config['topic_cooccurrence_threshold']:g}",
            unavailable="No topic assignments are available." if thematic_final_data is None else "",
        )

    if config["run_term_map"]:
        from .term_mapping import run_term_map

        if map_uses_thematic_input(config):
            map_data = thematic_input if thematic_input is not None else thematic_final_data
        else:
            map_data = processed_data
        run_stage(
            "11_term_mapping", "VOS term mapping", run_term_map, map_data, optional=True,
            config=map_settings, text_column=config["term_map_text_field"], lexical_vocabulary=lexical_vocab,
            lexical_settings=upstream_lexical_settings if lexical_map else None,
            unavailable="No preprocessed text is available." if map_data is None else "",
        )
        del map_data
    # Reuse aligned text and topic assignments. Raw metadata remains sufficient
    # for the other discovery reports even if a model could not be fitted.
    for name in config["discovery_reports"]:
        if name in source_reports:
            continue
        needs_topics = name == "radar" and config["discovery_settings"].get(name, {}).get("entity") in ("lda", "nmf")
        unavailable = "No topic assignments are available." if needs_topics and thematic_final_data is None else ""
        discovery(name, thematic_input if thematic_input is not None else processed_data, unavailable=unavailable)
    del thematic_input

    if config["run_topic_institutional"]:
        missing_institutions = blocked.get("Institutional analysis")
        topics = () if thematic_final_data is None or missing_institutions else sorted(
            thematic_final_data["Dominant_Topic"].dropna().unique(), key=lambda value: str(value)
        )
        if not len(topics):
            run_stage(
                "10_topic_institutions", "Topic institutional networks", run_topic_institutional_analysis,
                unavailable=missing_institutions or "No assigned LDA topics are available.",
            )
        for topic in topics:
            safe_topic = str(topic).replace(".", "_")
            run_stage(
                f"10_topic_{safe_topic}_institutions", f"Topic {topic} institutional network",
                run_topic_institutional_analysis, thematic_final_data, topic,
                top_n_plot=min(25, int(config["institutional_top_n_plot"])),
                max_institutions_per_paper=int(config["max_institutions_per_paper"]),
                include_dataset=False, optional=True,
            )
    del thematic_final_data

    no_institutions = ("Institutions_Extracted" in processed_data
                       and not processed_data["Institutions_Extracted"].str.len().gt(0).any())
    for index, analysis_name in enumerate(GLOBAL_INSTITUTIONAL_MODES, 1):
        if analysis_name not in config["institutional_networks"]:
            continue
        network_key = f"{20 + index:02d}_institutional_{analysis_name}"
        institutional = run_stage(
            network_key, f"Institutional networks: {analysis_name}",
            run_institutional_analysis, processed_data, analysis_name=analysis_name,
            unavailable="No institutional affiliations were resolved." if no_institutions else "",
            top_n_plot=int(config["institutional_top_n_plot"]),
            max_institutions_per_paper=int(config["max_institutions_per_paper"]),
            include_dataset=False, optional=True,
        )
        run_network_views(network_key, analysis_name, institutional)
        if config["run_communities"]:
            run_stage(
                f"{30 + index:02d}_communities_{analysis_name}", f"Community visualization: {analysis_name}",
                run_institutional_community_visualization, institutional,
                top_n_to_plot=int(config["community_top_n_global"]), optional=True,
                unavailable="No institutional network is available." if institutional is None else "",
            )
        del institutional
    gc.collect()

    manifest = pd.DataFrame(manifest_rows)
    manifest_excel = dataframe_excel(manifest, "Workflow manifest")
    archive.writestr("00_Workflow_Summary/full_workflow_manifest.xlsx", manifest_excel)
    archive.writestr("00_Workflow_Summary/full_workflow_manifest.csv", dataframe_csv(manifest))
    archive.writestr(
        "00_Workflow_Summary/selected_outputs.json",
        json.dumps({key: config[key] for key in WORKFLOW_DEFAULTS}, indent=2) + "\n",
    )
    if upstream_lexical_settings is not None:
        # Record the effective rules even if only a downstream map or topic model was requested.
        archive.writestr("00_Workflow_Summary/lexical_settings.json",
                         json.dumps(upstream_lexical_settings, indent=2, ensure_ascii=False) + "\n")
        included_files += 1
    archive.writestr(
        "00_Workflow_Summary/README.txt",
        (
            "Chronotome workflow results\n"
            f"Citation source: {SOURCE_LABELS[citation_source]}. "
            "Comparison uses primary counts for the analytical reports. "
            "Repeated observations are never summed.\n"
            "The manifest lists the selected analyses, required preparation, and any stages skipped.\n"
            "Each analysis folder contains the available results for that selection.\n"
        ).encode("utf-8"),
    )
    included_files += 4
    archive.close()
    exports = {
        "chronotome_complete_background_workflow.zip": archive_buffer.getvalue(),
        "full_workflow_manifest.xlsx": manifest_excel,
    }
    notify("Complete workflow", "complete", f"{included_files:,} files packaged")
    return {
        "processed_data": processed_data,
        "stages": stage_summaries, "manifest": manifest,
        "warnings": list(dict.fromkeys(warnings)), "exports": exports,
        "metadata": {
            "packaged_files": included_files,
            "documents": len(processed_data),
            "final_rss_mb": round(_rss_megabytes(), 1),
            "ingestion": ingestion_metadata,
            "citation_source": citation_source,
            "citation_comparison": comparison_summary,
            "analysis_readiness": analysis_readiness,
        },
        "config": config,
    }
