"""Guided institutional and geographic entity-resolution page."""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import streamlit as st

from chronotome_core import run_entity_resolution
from chronotome_ui.cleaning_review import render_cleaning_review
from chronotome_ui.joint_affiliation_review import render_joint_affiliation_review
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.state import clear_downstream_state, guided_handoff, workflow_blocker
from chronotome_core.entity_resolution import validate_institution_alias_json


def _alias_summary_table(alias_info: dict) -> pd.DataFrame:
    table = pd.DataFrame(alias_info["summary"].items(), columns=["Alias-map measure", "Value"])
    table["Value"] = table["Value"].astype(str)
    return table


def _save_resolution(result: dict, source_signature: tuple, decisions: tuple, notice: str) -> None:
    previous = st.session_state.get("entity_resolution_signature")
    if previous is None or previous[0] != source_signature:
        st.session_state.pop("entity_joint_committed_names", None)
    clear_downstream_state("entity_review")
    st.session_state["entity_resolution_results"] = result
    credits_signature = tuple(
        (address, tuple(names)) for address, names in sorted(result["joint_affiliation_credits"].items())
    )
    st.session_state["entity_resolution_signature"] = source_signature, decisions, credits_signature
    st.session_state["entity_cleaning_decisions"] = decisions
    st.session_state.pop("entity_cleaning_preview", None)
    st.session_state.pop("entity_cleaning_lookup", None)
    st.session_state["entity_resolution_notice"] = notice
    st.rerun()


def _apply_review(dataset, results, source_signature, decisions, credits, notice) -> None:
    """Rebuild both review types from the committed source and alias map."""
    active_alias = io.BytesIO(results["alias_info"]["content"])
    active_alias.name = results["alias_info"]["name"]
    with st.spinner("Updating the article dataset and exports…"):
        reviewed = run_entity_resolution(
            dataset, alias_json_file=active_alias, cleaning_decisions=decisions,
            joint_affiliation_credits=credits,
        )
    _save_resolution(reviewed, source_signature, decisions, notice + " Rerun any analyses that used the previous dataset.")


def render_entity_resolution():
    """Resolve and review the only available guided input: the ingestion result."""
    st.title("Entity resolution")
    dataset, dataset_signature, label = guided_handoff("Entity resolution")
    if dataset is None:
        st.info("Complete Data ingestion before resolving entities.")
        return
    if "Affiliations" not in dataset:
        st.error("No Affiliations column found. Check the field mapping in Data ingestion.")
        return
    st.caption(f"{len(dataset):,} publications from {label} · {dataset['Affiliations'].notna().mean():.1%} with affiliations")
    missing = [column for column in ("Title", "Publication Year", "DOI") if column not in dataset]
    if missing:
        st.warning(f"Optional linking fields missing: {', '.join(missing)}")

    st.markdown("## 1. Institution names and aliases")
    alias_choice = st.radio(
        "Institution alias source",
        ["Bundled institution alias map", "Upload an updated institutions.json"],
        horizontal=True, key="entity_alias_source",
    )
    alias_upload = None
    if alias_choice.startswith("Upload"):
        alias_upload = st.file_uploader(
            "Upload institutions.json", type=["json"], key="institution_alias_upload",
            help="Expected structure: standardized institution name mapped to a list of aliases.",
        )
        if not alias_upload:
            st.info("Upload the updated JSON to validate it before entity resolution.")

    alias_info = None
    alias_signature = None
    if alias_choice.startswith("Bundled") or alias_upload:
        try:
            alias_info = validate_institution_alias_json(alias_upload)
            alias_signature = hashlib.sha256(alias_info["content"]).hexdigest()
            st.dataframe(_alias_summary_table(alias_info), width="stretch", hide_index=True)
            if alias_info["collisions"].empty:
                st.success("No conflicting institution names found.")
            else:
                st.warning(
                    f"The alias map is valid but contains {len(alias_info['collisions']):,} normalized-key collisions. "
                    "Chronotome keeps the first mapping; review the collision table after processing."
                )
            with st.expander("How Chronotome uses a custom alias map"):
                st.write(
                    "Chronotome loads the institution names and aliases from the selected JSON. "
                    "The bundled map may add aliases only for institutions already present in that file. "
                    "Conflicting aliases retain the first mapping and are reported."
                )
        except ValueError as exc:
            st.error(str(exc))

    st.markdown("## 2. Resolve institutions and countries")
    with st.expander("How Chronotome matches affiliations"):
        st.write(
            "Chronotome separates addresses at semicolons, expands abbreviations and checks institution "
            "names against the alias map. For shared names, it checks the city, country and supporting "
            "address details before assigning a campus. It uses the end of each address to "
            "identify the country. Each institution and country counts once per paper."
        )
        st.write(
            "You can credit more than one institution at a shared address during review. "
            "A collaboration link requires separate affiliation addresses."
        )
    ready = alias_info is not None
    source_signature = (dataset_signature, alias_signature)
    results = st.session_state.get("entity_resolution_results")
    prior_signature = st.session_state.get("entity_resolution_signature")
    decisions = st.session_state.get("entity_cleaning_decisions", ())
    credits = results.get("joint_affiliation_credits", {}) if results is not None else {}
    options_changed = prior_signature is not None and prior_signature[0] != source_signature
    if options_changed:
        st.info("The selected alias options are a draft. Analyses still use the last resolved dataset.")
        if decisions or credits:
            st.caption("Running entity resolution with a different source starts a new review.")
    notice = st.session_state.pop("entity_resolution_notice", None)
    if notice:
        st.success(notice)
    if st.button("Run entity resolution", type="primary", disabled=not ready, key="run-entity-resolution"):
        try:
            next_decisions = () if options_changed else decisions
            next_credits = {} if options_changed else credits
            with st.spinner("Matching affiliations to institutions and countries…"):
                result = run_entity_resolution(
                    dataset, alias_json_file=alias_upload, cleaning_decisions=next_decisions,
                    joint_affiliation_credits=next_credits,
                )
            _save_resolution(result, source_signature, next_decisions, "Entity resolution complete.")
        except (ValueError, KeyError) as exc:
            st.error(f"Entity resolution could not run: {exc}")
        except Exception as exc:
            st.error(f"An unexpected affiliation value stopped entity resolution: {exc}")

    if results is None or prior_signature is None:
        return
    if "joint_affiliation_credits" not in results or "combined_affiliation_review" not in results["audit"]:
        st.info("Rerun entity resolution to review joint institutions and combined addresses.")
        return
    for warning in results["warnings"]:
        st.warning(warning)

    st.markdown("## 3. Review names and keywords")
    updated = render_cleaning_review(results, prior_signature, decisions)
    if updated is not None:
        try:
            notice = "Mapping applied." if len(updated) > len(decisions) else "Last mapping undone."
            _apply_review(dataset, results, prior_signature[0], updated, credits, notice)
        except ValueError as exc:
            st.error(f"The cleaning decisions could not be applied: {exc}")
    combined_review = results["audit"]["combined_affiliation_review"]
    if not combined_review.empty:
        st.caption(
            "For combined addresses flagged in the Cleaning report, check which authors the original "
            "publication links to each institution before adding publication credit."
        )
    updated_credits = render_joint_affiliation_review(
        results["audit"]["multiple_named_institutions"], credits, combined_review
    )
    if updated_credits is not None:
        try:
            _apply_review(
                dataset, results, prior_signature[0], decisions, updated_credits,
                "Joint-affiliation publication credits updated.",
            )
        except ValueError as exc:
            st.error(f"The joint-affiliation credits could not be applied: {exc}")

    st.markdown("## 4. Results and downloads")
    overview_tab, affiliations_tab, articles_tab, cleaning_tab, aliases_tab, downloads_tab = st.tabs(
        ["Overview", "Affiliation-level table", "Article-level summary", "Cleaning report", "Alias audit", "Downloads"]
    )
    with overview_tab:
        st.dataframe(results["audit"]["summary"], width="stretch", hide_index=True)
        left, right = st.columns(2)
        with left:
            st.markdown("#### Most frequent institutions")
            st.dataframe(results["audit"]["institution_frequencies"].head(25), width="stretch", hide_index=True)
        with right:
            st.markdown("#### Most frequent countries")
            st.dataframe(results["audit"]["country_frequencies"].head(25), width="stretch", hide_index=True)
    with affiliations_tab:
        st.caption(f"Showing the first 200 of {len(results['affiliations']):,} extracted affiliation rows.")
        st.dataframe(results["affiliations"].head(200), width="stretch", hide_index=True)
    with articles_tab:
        st.caption(
            "Institutions_Extracted lists institutions credited for the publication. "
            "Institutions_Network_Eligible lists institutions that can form network edges."
        )
        columns = [column for column in ["Title", "Publication Year", "Author Full Names", "Authors",
                   "Institutions_Extracted", "Institutions_Network_Eligible", "Countries_Extracted",
                   "Author Keywords", "Keywords Plus",
                   "Country_Count", "Collaboration_Type"]
                   if column in results["article_summary"]]
        st.dataframe(results["article_summary"][columns].head(200), width="stretch", hide_index=True)
    with cleaning_tab:
        st.markdown("#### Abbreviation expansions")
        if results["audit"]["abbreviations"].empty:
            st.info("No configured abbreviations were expanded.")
        else:
            st.dataframe(results["audit"]["abbreviations"], width="stretch", hide_index=True)
        st.markdown("#### Institution name patterns")
        st.dataframe(results["audit"]["complex_patterns"], width="stretch", hide_index=True)
        st.markdown("#### Affiliations without an identified institution")
        missing = results["audit"]["unresolved_institutions"]
        if missing.empty:
            st.caption("No unresolved institutions were found.")
        else:
            st.caption(f"Showing up to 100 of {len(missing):,} distinct affiliations. The full table is in the ZIP.")
            st.dataframe(missing.head(100), width="stretch", hide_index=True)
        st.markdown("#### Affiliations with several recognized institutions")
        multiple = results["audit"]["multiple_named_institutions"]
        if multiple.empty:
            st.caption("No affiliation contained multiple distinct names recognized by the dictionary.")
        else:
            st.caption(
                f"Showing up to 100 of {len(multiple):,} distinct affiliations. This is a review of the parser's "
                "original selection, the recognized candidates, and which candidates received approved publication credit. "
                "Approved credits do not add edges to the institutional network. The full table is in the ZIP."
            )
            st.dataframe(multiple.head(100), width="stretch", hide_index=True)
        st.markdown("#### Combined addresses to verify")
        if combined_review.empty:
            st.caption("No combined addresses were flagged for author–affiliation review.")
        else:
            st.caption(
                f"Showing up to 100 of {len(combined_review):,} flagged affiliation rows. "
                "Check the original author–address links before approving additional publication "
                "credit. A flag alone does not add an institution or a network link."
            )
            st.dataframe(combined_review.head(100), width="stretch", hide_index=True)
        st.markdown("#### Unresolved country fragments")
        if results["audit"]["unresolved_countries"].empty:
            st.success("All detected country fragments were standardized.")
        else:
            st.dataframe(results["audit"]["unresolved_countries"], width="stretch", hide_index=True)
    with aliases_tab:
        st.markdown("#### Applied institution alias mappings")
        st.dataframe(results["audit"]["aliases"].head(100), width="stretch", hide_index=True)
        st.markdown("#### Conflicting aliases")
        if results["alias_info"]["collisions"].empty:
            st.success("No alias collisions were detected.")
        else:
            st.dataframe(results["alias_info"]["collisions"], width="stretch", hide_index=True)
        with st.expander("Bundled institutions not present in the selected JSON"):
            st.dataframe(results["alias_info"]["backup_ignored"], width="stretch", hide_index=True)
    with downloads_tab:
        exports = results["exports"]
        st.download_button(
            "Download all entity-resolution outputs (ZIP)",
            exports["chronotome_entity_resolution_outputs.zip"],
            "chronotome_entity_resolution_outputs.zip", "application/zip", type="primary",
        )
        for filename, label, mime in (
            ("exploded_affiliations_list.csv", "Affiliation-level table (CSV)", "text/csv"),
            ("exploded_affiliations_list.xlsx", "Affiliation-level table (Excel)", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            ("final_article_summary_with_countries.csv", "Article-level summary (CSV)", "text/csv"),
            ("final_article_summary_with_countries.xlsx", "Article-level summary (Excel)", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            ("multiple_named_institutions.csv", "Joint-affiliation review (CSV)", "text/csv"),
            ("combined_affiliation_review.csv", "Combined-address author-link review (CSV)", "text/csv"),
            ("active_institutions.json", "Active institutions.json", "application/json"),
        ):
            if filename in exports:
                st.download_button(f"Download {label}", exports[filename], filename, mime, key=f"entity-{filename}")

    st.divider()
    st.markdown("#### Where next?")
    st.caption("For Countries & collaboration, run Corpus & production first.")
    corpus, thematic, institutional, discovery = st.columns(4)
    if corpus.button("Continue to corpus & production", type="primary", key="entity-to-corpus"):
        navigate_to_page("Corpus & production")
    if thematic.button("Go to thematic analysis", key="entity-to-thematic",
                       disabled=bool(workflow_blocker("Thematic analysis"))):
        navigate_to_page("Thematic analysis")
    if institutional.button("Go to institutional networks", key="entity-to-institutional",
                            disabled=bool(workflow_blocker("Institutional analysis"))):
        navigate_to_page("Institutional analysis")
    if discovery.button("Research discovery", key="entity-to-discovery"):
        navigate_to_page("Research discovery")
