"""Source-aware Streamlit ingestion and harmonization page."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256

import streamlit as st

from chronotome_core import DEFAULT_CONFIG, run_ingestion
from chronotome_ui.import_review import render_import_review
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.state import clear_downstream_state, readiness_for_display


def render_ingestion():
    """Review uploads, harmonize a collection and retain the completed corpus."""
    st.title("Data ingestion")
    if st.toggle("Reopen a prepared Chronotome project", key="ingestion-open-project"):
        _open_project()
        return
    st.markdown("## 1. Upload bibliographic exports")
    request = render_import_review("ingestion")
    if request is None:
        if "ingestion_results" not in st.session_state:
            return
        if st.session_state.get("ingestion-files"):
            st.info("Your previous corpus stays in use until you finish importing these files.")
        elif st.toggle("Show the last completed dataset and downloads"):
            _ingestion_results(st.session_state["ingestion_results"])
        return

    st.markdown("## 3. Merge records and remove duplicates")
    rules_tab, schema_tab, linkage_tab, time_tab = st.tabs(
        ["Cleaning rules", "Fields", "Duplicate matching", "Year filter"]
    )
    with rules_tab:
        st.markdown(
            """
#### Names and references

- **Scopus authors:** split on semicolons, trim whitespace, and join with `; `.
- **WoS authors:** prefer semicolons; use commas only when no semicolon is present; join with `; `.
- **Scopus internal IDs:** remove numeric parenthetical codes such as `(57211158827)` from full names.
- **Cited references:** keep reference text separate from the number of references and the number of citations received.
            """
        )
    with schema_tab:
        st.markdown(
            """
#### Source and field mapping

Chronotome maps each export to a common set of fields. `Primary Database` identifies the selected record, `Databases` lists all contributing sources and `Source Files` lists their uploaded filenames.

The field mapping table shows where each original column appears in the combined dataset.
            """
        )
    with linkage_tab:
        st.markdown(
            """
#### How duplicate records are combined

Chronotome matches records by DOI, ignoring differences in case, spaces, resolver links and trailing citation punctuation. Records without a DOI can match each other only when both the normalized title and publication year agree.

The record with the most citations supplies the main details. Ties follow import order. Other records in the group fill gaps, and all contributing databases and filenames are retained.
            """
        )
    with time_tab:
        st.markdown(
            """
#### Incomplete years

To exclude a year that is still being indexed, keep only papers published before the collection year. Turn the filter off to include all years.
            """
        )
    st.markdown("### Publication years")
    set_left, set_mid, set_right = st.columns(3)
    enable_time_filter = set_left.checkbox(
        "Exclude collection year and later", value=bool(DEFAULT_CONFIG["enable_time_filter"]),
        key="ingestion_time_filter",
        help="Use this to avoid incomplete indexing for the current collection year.",
    )
    cutoff_source = set_mid.radio(
        "Cutoff source", ["Manual collection year", "Current system year"],
        disabled=not enable_time_filter, key="ingestion_cutoff_source",
    )
    collection_year = set_right.number_input(
        "Collection year", 1900, datetime.now().year + 5, datetime.now().year,
        disabled=not enable_time_filter or cutoff_source == "Current system year",
        key="ingestion_collection_year",
    )
    processing_signature = (
        request.signature,
        enable_time_filter,
        cutoff_source if enable_time_filter else "Disabled",
        int(collection_year) if enable_time_filter and cutoff_source == "Manual collection year" else None,
    )
    if st.button("Harmonize and deduplicate", type="primary"):
        try:
            with st.spinner("Combining records and counting duplicates…"):
                new_result = run_ingestion(
                    import_plan=request.plan(),
                    config={"enable_time_filter": enable_time_filter,
                            "collection_year": (int(collection_year) if enable_time_filter and
                                                cutoff_source == "Manual collection year" else None)},
                )
                clear_downstream_state("ingestion")
                st.session_state["ingestion_results"] = new_result
                st.session_state["ingestion_result_signature"] = processing_signature
            st.success("Your publication dataset is ready.")
        except ValueError as exc:
            st.error(f"Chronotome could not complete ingestion: {exc}")

    results = st.session_state.get("ingestion_results")
    if results is None:
        return
    if st.session_state.get("ingestion_result_signature") != processing_signature:
        st.info("Import the new selection to replace your previous corpus.")
        return
    _ingestion_results(results)


def _linked_tables(results):
    tables = {name: table for name, table in results["linked_tables"].items() if not table.empty}
    if not tables:
        return
    with st.expander("Publication details and source observations"):
        name = st.selectbox("Linked table", list(tables),
                            format_func=lambda key: key.replace("_", " ").capitalize())
        table = tables[name]
        st.caption(f"{len(table):,} rows · Preview of the first 100. Join to the publications on Chronotome_ID.")
        st.dataframe(table.head(100), hide_index=True, width="stretch")
        filename = f"linked_tables/{name}.csv"
        st.download_button("Download table", results["exports"][filename], f"{name}.csv", "text/csv")


def _open_project():
    from chronotome_core.project import open_project

    st.caption("Upload the ZIP you saved in Data ingestion. It restores the publications "
               "and source tables. It does not restore models or page settings.")
    upload = st.file_uploader("Chronotome ingestion ZIP", type="zip", key="prepared-project")
    if upload is None:
        return
    signature = ("project", sha256(upload.getvalue()).hexdigest())
    if st.button("Open project", type="primary"):
        try:
            restored = open_project(upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            return
        clear_downstream_state("ingestion")
        st.session_state["ingestion_results"] = restored
        st.session_state["ingestion_result_signature"] = signature
    if st.session_state.get("ingestion_result_signature") == signature:
        _project_preview(st.session_state["ingestion_results"])


def _project_preview(results):
    st.success(f"Restored {len(results['processed_data']):,} publications.")
    st.dataframe(results["processed_data"].head(100), hide_index=True, width="stretch")
    _readiness(results)
    _linked_tables(results)
    if st.button("Continue to entity resolution", type="primary"):
        navigate_to_page("Entity resolution")


def _readiness(results):
    st.dataframe(readiness_for_display(results["readiness"]), hide_index=True, width="stretch")
    st.caption("Coverage counts papers with usable inputs. References and funding are reported for "
               "data assessment. Network availability is checked again after entity resolution.")
    exports = results["exports"]
    st.download_button("Download readiness report", exports["dataset_readiness.xlsx"],
                       "dataset_readiness.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if "metadata_coverage.png" in exports:
        with st.expander("Metadata coverage by database"):
            st.caption("Each database column counts input records contributing to the retained papers. "
                       "After fusion counts each retained publication once. A dash means the field "
                       "was not supplied; 0% means it was supplied but empty.")
            st.image(exports["metadata_coverage.png"], width=660)
            for button, (ext, mime) in zip(st.columns(5), (
                ("png", "image/png"), ("pdf", "application/pdf"), ("svg", "image/svg+xml"),
                ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"), ("csv", "text/csv")
            )):
                path = "metadata_coverage." + ext
                button.download_button(ext.upper(), exports[path], path, mime, key="coverage-" + ext)


def _ingestion_results(results):
    if "prisma" not in results:
        _project_preview(results)
        return
    for warning in results["warnings"]:
        st.warning(warning)
    st.markdown("## 4. Dataset readiness")
    _readiness(results)
    _linked_tables(results)
    enrichment = results["dimensions_enrichment"]
    if not enrichment.empty:
        with st.expander(f"Dimensions enrichment · {results['metadata']['dimensions_pairs']:,} matched pairs"):
            st.dataframe(enrichment, hide_index=True, width="stretch")
            st.download_button("Download match report", results["exports"]["dimensions_enrichment.csv"],
                               "dimensions_enrichment.csv", "text/csv")
    with st.expander("Import manifest"):
        st.dataframe(results["import_manifest"], hide_index=True, width="stretch")
        if not results["overlaps"].empty:
            st.dataframe(results["overlaps"], hide_index=True, width="stretch")

    st.markdown("## 5. Import results and downloads")
    cleaning_result_tab, schema_result_tab, dedup_result_tab, temporal_result_tab, prisma_tab, dataset_tab, downloads_tab = st.tabs(
        ["Cleaning", "Field mapping", "Duplicates", "Year filter", "PRISMA", "Publications", "Downloads"]
    )
    with cleaning_result_tab:
        st.markdown("#### Changes by source file")
        st.dataframe(results["preprocessing_audit"]["source_summary"], width="stretch", hide_index=True)
        st.caption(
            "The audit lists changes to author formatting and counts references separately from citations received."
        )
    with schema_result_tab:
        st.markdown("#### Original and combined fields")
        mapping = results["preprocessing_audit"]["schema_mapping"]
        database = st.selectbox("Show mapping for", sorted(mapping["Database"].unique()), key="mapping_database")
        st.dataframe(mapping[mapping["Database"] == database], width="stretch", hide_index=True)
        with st.expander("Fields in the combined dataset"):
            st.dataframe(results["preprocessing_audit"]["final_schema"], width="stretch", hide_index=True)
    with dedup_result_tab:
        st.markdown("#### Duplicate records by matching rule")
        st.dataframe(results["deduplication_audit"]["summary"], width="stretch", hide_index=True)
        st.markdown("#### Matching rules")
        st.dataframe(results["deduplication_audit"]["rules"], width="stretch", hide_index=True)
        enrichment = results["deduplication_audit"]["enrichment_by_column"]
        if enrichment.empty:
            st.info("No missing fields were filled from DOI matches.")
        else:
            st.markdown("#### Metadata recovered from DOI duplicates")
            st.dataframe(enrichment, width="stretch", hide_index=True)
    with temporal_result_tab:
        st.dataframe(results["temporal_audit"], width="stretch", hide_index=True)
        if not results["config"]["enable_time_filter"]:
            st.warning("The time filter was disabled. The latest year may be incomplete in annual production plots.")
    with prisma_tab:
        st.code(results["prisma_text"], language=None)
        st.dataframe(results["prisma_table"], width="stretch", hide_index=True)
        report = results["prisma"]
        expected = report["merged_total"] - report["removed_by_doi"] - report["removed_by_title_year"] - report["excluded_by_time_filter"]
        if expected == report["final_total"]:
            st.success("The record counts match the final dataset.")
        else:
            st.warning("The record counts do not match the final dataset. Check the duplicate records.")
    with dataset_tab:
        st.metric("Final unique records", f"{len(results['processed_data']):,}")
        st.dataframe(results["processed_data"].head(100), width="stretch", hide_index=True)
        if not results["duplicate_doi_records"].empty:
            with st.expander("Records with matching DOIs"):
                st.dataframe(results["duplicate_doi_records"].head(100), width="stretch", hide_index=True)
    with downloads_tab:
        exports = results["exports"]
        st.download_button(
            "Download project and import tables (ZIP)", exports["chronotome_ingestion_outputs.zip"],
            "chronotome_ingestion_outputs.zip", "application/zip", type="primary",
        )
        st.download_button(
            "Download final dataset (CSV)", exports["merged_bibliometric_dataset.csv"],
            "merged_bibliometric_dataset.csv", "text/csv",
        )
        st.download_button(
            "Download final dataset (Excel)", exports["merged_bibliometric_dataset.xlsx"],
            "merged_bibliometric_dataset.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        st.download_button(
            "Download PRISMA textual report", exports["prisma_text_report.txt"],
            "prisma_text_report.txt", "text/plain",
        )
        for name, content in exports.items():
            if name in {"import_manifest.csv", "dataset_readiness.csv", "import_overlap.csv"}:
                st.download_button(f"Download {name.replace('_', ' ')}", content, name, "text/csv")
            if name.startswith("stitched_") and name.endswith(".csv"):
                st.download_button(f"Download {name}", content, name, "text/csv", key=f"result-{name}")
    st.divider()
    st.markdown("#### Where next?")
    if st.button("Continue to entity resolution", type="primary"):
        navigate_to_page("Entity resolution")
