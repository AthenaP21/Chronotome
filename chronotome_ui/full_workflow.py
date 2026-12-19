"""Plan a batch of analyses and download their results together."""

from __future__ import annotations

import gc
from datetime import datetime

import streamlit as st

from chronotome_core import DEFAULT_CONFIG, run_chronotome
from chronotome_core.batch_discovery import DISCOVERY_REPORTS
from chronotome_core.citation_sources import citation_view, observed_sources
from chronotome_core.preprocessing import apply_time_filter, harmonize
from chronotome_core.readiness import dataset_readiness, limitations
from chronotome_core.institutional_bibliometrics import GLOBAL_INSTITUTIONAL_MODES
from chronotome_core.map_term_sources import KEYWORD_FIELDS, SINGLE_TEXT_FIELDS, TERM_SOURCE_LABELS, resolve_map_thesaurus
from chronotome_core.regions import COUNTRY_OPTIONS, REGION_PRESETS
from chronotome_core.term_mapping import resolve_term_map_config
from chronotome_core.vocabulary import VOCABULARY_SOURCES, available_vocabulary_sources
from chronotome_core.workflow_plan import ADVANCED_ANALYSES, REGIONAL_SCOPES, uses_concepts, workflow_plan
from chronotome_ui.batch_controls import batch_profile, extra_limitations, extra_settings
from chronotome_ui.concept_controls import concept_options, describe_map_units
from chronotome_ui.import_review import render_import_review
from chronotome_ui.duplicate_review import render_duplicate_review
from chronotome_ui.citation_sources import render_citation_source
from chronotome_ui.lexical_controls import parse_thesaurus_text, render_lexical_controls
from chronotome_ui.state import readiness_for_display
from chronotome_ui.vocabulary import render_vocabulary_sources


_OUTPUT_LABELS = {
    "run_corpus": "Corpus and production trends",
    "run_geographic": "Geographic distribution and country collaboration",
    "run_thematic_preprocessing": "Term frequencies and word clouds",
    "run_topic_models": "LDA and NMF topic assignments and trends",
    "run_advanced_thematic": "Topic impact, co-occurrence and specialization",
    "run_topic_agreement": "LDA and NMF topic agreement",
    "run_term_map": "VOS term map",
    "run_topic_institutional": "Institutional networks by LDA topic",
    "run_communities": "Community maps for the selected global networks",
    "run_network_backbone": "Network backbone",
    "run_time_machine": "Time Machine",
}
_SCOPE_LABELS = {
    "All": "All publications", "MCP": "Multi-country (MCP)", "SCP": "Single-country (SCP)",
}
_DISCOVERY_HELP = {
    "partnerships": "Find potential partners without a joint paper in this corpus. Optionally check later collaborations.",
    "database_sensitivity": "Compare coverage, rankings and collaboration links across databases and the combined corpus.",
    "radar": "Find years when a term, topic, author, institution, country or journal gained an unusual share of papers.",
    "lineages": "Follow groups of related terms as they persist, split or merge across periods.",
    "diversity": "Measure how publications are distributed across subjects in one classification system.",
}


def _set_output_preset(standard):
    """Only update output widgets; keep uploaded files and analysis settings."""
    for name in _OUTPUT_LABELS:
        st.session_state[f"full-output-{name}"] = standard and DEFAULT_CONFIG[name]
    for name in ADVANCED_ANALYSES:
        st.session_state[f"full-output-advanced-{name}"] = standard and name in DEFAULT_CONFIG["advanced_analyses"]
    for name in DISCOVERY_REPORTS:
        st.session_state[f"full-output-discovery-{name}"] = standard and name in DEFAULT_CONFIG["discovery_reports"]
    st.session_state["full-output-cases"] = standard and bool(DEFAULT_CONFIG["country_case_studies"])
    st.session_state.pop("full-case-countries", None)
    for name in GLOBAL_INSTITUTIONAL_MODES:
        st.session_state[f"full-output-{name}"] = standard and name in DEFAULT_CONFIG["institutional_networks"]
    defaults = DEFAULT_CONFIG["regional_networks"] if standard else ()
    st.session_state["full-output-regions"] = list(dict.fromkeys(region for region, _ in defaults))
    for region in REGION_PRESETS:
        for scope in REGIONAL_SCOPES:
            st.session_state.pop(f"full-output-regional-{region}-{scope}", None)


def _select_discovery():
    # The same capability checks as individual clicks run before rendering each checkbox.
    for name in DISCOVERY_REPORTS:
        st.session_state[f"full-output-discovery-{name}"] = True


def _output_choices(blocked):
    selection = {}

    def tick(container, label, name, default, *, help=None, disabled=False):
        key = f"full-output-{name}"
        reason = blocked.get("Institutional analysis" if name in GLOBAL_INSTITUTIONAL_MODES else name)
        if reason:
            disabled, help = True, reason
        if disabled:
            st.session_state[key] = False
        else:
            st.session_state.setdefault(key, default)
        return container.checkbox(label, key=key, help=help, disabled=disabled)

    def option(name, *, help=None):
        selection[name] = tick(st, _OUTPUT_LABELS[name], name, DEFAULT_CONFIG[name], help=help)

    clear, standard = st.columns(2)
    clear.button("Clear optional outputs", key="full-clear-outputs", on_click=_set_output_preset, args=(False,))
    standard.button("Restore standard selection", key="full-standard-outputs", on_click=_set_output_preset, args=(True,))
    with st.expander("Corpus and geography", expanded=True):
        option("run_corpus", help="Production by year, authorship, citations and source rankings.")
        option("run_geographic", help="Country productivity, domestic and international collaboration, and country networks.")
        cases = tick(st, "Country case studies", "cases", bool(DEFAULT_CONFIG["country_case_studies"]),
                     help="Add a country profile without having to include the full geographic report.")
        selection["country_case_studies"] = ()
        if cases:
            countries = st.multiselect(
                "Countries to profile", COUNTRY_OPTIONS, key="full-case-countries",
                placeholder="Automatic: country with the most publications",
            )
            selection["country_case_studies"] = tuple(countries) or ("Top country",)
    with st.expander("Citation and source analyses"):
        columns = st.columns(2)
        selection["advanced_analyses"] = tuple(
            name for i, (name, label) in enumerate(ADVANCED_ANALYSES.items())
            if tick(columns[i % 2], label, f"advanced-{name}", name in DEFAULT_CONFIG["advanced_analyses"])
        )
    with st.expander("Terms and topics"):
        option("run_thematic_preprocessing")
        option("run_term_map", help="Map terms that occur together. No topic model is needed.")
        if selection["run_term_map"]:
            source = st.selectbox("Terms to map", list(TERM_SOURCE_LABELS), format_func=TERM_SOURCE_LABELS.__getitem__,
                                  key="full-term-source")
            selection["term_map_config"] = {"term_source": source}
            describe_map_units(source)
            if source == "raw_text":
                selection["term_map_text_field"] = st.selectbox("Text field to map", SINGLE_TEXT_FIELDS, key="full-map-field")
        option("run_topic_models", help="Chronotome selects the number of topics for each model.")
        option("run_topic_agreement", help="Cross-tabulate each paper’s main LDA and NMF topics.")
        option("run_advanced_thematic")
    with st.expander("Global and topic-specific institutional networks"):
        st.caption("Choose which publications contribute to each global network.")
        columns = st.columns(len(GLOBAL_INSTITUTIONAL_MODES))
        selection["institutional_networks"] = tuple(
            name for column, (name, scope) in zip(columns, GLOBAL_INSTITUTIONAL_MODES.items())
            if tick(column, _SCOPE_LABELS[scope], name, name in DEFAULT_CONFIG["institutional_networks"])
        )
        name = "run_communities"
        selection[name] = tick(st, _OUTPUT_LABELS[name], name, DEFAULT_CONFIG[name],
                               disabled=not selection["institutional_networks"],
                               help="Adds a separate community map to each selected global network.")
        option("run_topic_institutional", help="Build one network per assigned LDA topic, independently of the global networks.")
    with st.expander("Regional networks"):
        defaults = DEFAULT_CONFIG["regional_networks"]
        st.session_state.setdefault("full-output-regions", list(dict.fromkeys(region for region, _ in defaults)))
        reason = blocked.get("Regional analysis")
        if reason:
            st.session_state["full-output-regions"] = []
        regions = st.multiselect(
            "Regions or membership groups", list(REGION_PRESETS),
            key="full-output-regions", placeholder="Choose regions, e.g. EU-27 or OECD",
            disabled=bool(reason), help=reason,
        )
        st.caption("Choose the publication scopes separately for each region.")
        pairs, missing_scopes = [], []
        for region in (label for label in REGION_PRESETS if label in regions):
            st.markdown(f"**{region}**")
            default_scopes = {s for r, s in defaults if r == region} or {"All"}
            scopes = [scope for column, scope in zip(st.columns(len(REGIONAL_SCOPES)), REGIONAL_SCOPES)
                      if tick(column, _SCOPE_LABELS[scope], f"regional-{region}-{scope}", scope in default_scopes)]
            if not scopes:
                missing_scopes.append(region)
            pairs.extend((region, scope) for scope in scopes)
        selection["regional_networks"] = tuple(pairs)
    with st.expander("Network backbone & Time Machine"):
        has_network = bool(selection["institutional_networks"] or selection["regional_networks"])
        st.caption("Applies to each selected global or regional network." if has_network else
                   "Choose at least one global or regional network above.")
        for name, help_text in (
            ("run_network_backbone", "Highlight the strongest links or those most important to either partner."),
            ("run_time_machine", "Compare two periods on the same map and highlight the largest changes."),
        ):
            selection[name] = tick(st, _OUTPUT_LABELS[name], name, DEFAULT_CONFIG[name],
                                   disabled=not has_network, help=help_text)
    with st.expander("Research discovery"):
        st.button("Select all available discovery reports", on_click=_select_discovery,
                  key="full-select-discovery", disabled=all(f"discovery-{name}" in blocked for name in DISCOVERY_REPORTS))
        selection["discovery_reports"] = tuple(
            name for name, label in DISCOVERY_REPORTS.items()
            if tick(st, label, f"discovery-{name}", name in DEFAULT_CONFIG["discovery_reports"],
                    help=_DISCOVERY_HELP[name])
        )
    return selection, missing_scopes


def _run_preview(selection, plan):
    st.markdown("#### ZIP contents")
    st.write("The cleaned dataset, resolved affiliations and workflow manifest are always included.")
    reports = [_OUTPUT_LABELS[k] for k in ("run_corpus", "run_geographic") if selection[k]]
    if selection["country_case_studies"]:
        reports.append("Country profiles: " + ", ".join(selection["country_case_studies"]))
    reports.extend(ADVANCED_ANALYSES[k] for k in selection["advanced_analyses"])
    terms = [_OUTPUT_LABELS[k] for k in ("run_thematic_preprocessing", "run_term_map", "run_topic_models",
                                         "run_topic_agreement", "run_advanced_thematic") if selection[k]]
    if selection["run_advanced_thematic"]:
        terms[-1] += f" ({selection['topic_cooccurrence_model']} co-occurrence)"
    if reports:
        st.markdown("**Corpus, countries and citations:** " + " · ".join(reports))
    if terms:
        st.markdown("**Terms and topics:** " + " · ".join(terms))
    networks = selection["institutional_networks"]
    if networks:
        scopes = [_SCOPE_LABELS[GLOBAL_INSTITUTIONAL_MODES[name]] for name in networks]
        extra = " (with a community map for each)" if selection["run_communities"] else ""
        st.markdown("**Global networks:** " + " · ".join(scopes) + extra)
    if selection["run_topic_institutional"]:
        st.markdown("**Topic networks:** one institutional network per assigned LDA topic.")
    pairs = selection["regional_networks"]
    if pairs:
        regional = {}
        for region, scope in pairs:
            regional.setdefault(region, []).append(_SCOPE_LABELS[scope])
        summary = "; ".join(f"{r}: {', '.join(scopes)}" for r, scopes in regional.items())
        st.markdown(f"**Regional networks ({len(pairs)}):** {summary}.")
    overlays = [_OUTPUT_LABELS[k] for k in ("run_network_backbone", "run_time_machine") if selection[k]]
    if overlays:
        st.markdown("**Additional network views:** " + " · ".join(overlays))
    discovery = selection["discovery_reports"]
    if discovery:
        st.markdown("**Research discovery:** " + " · ".join(DISCOVERY_REPORTS[k] for k in discovery))
    if plan and not any((reports, terms, networks, pairs, discovery, selection["run_topic_institutional"])):
        st.caption("Preparation only. No optional analyses or maps will run.")
    if plan is not None:
        needed = [label for active, option, label in (
            (plan.geographic, "run_geographic", "country counts"),
            (plan.thematic, "run_thematic_preprocessing", "text preprocessing"),
            (plan.topics, "run_topic_models", "automatic LDA/NMF topic selection and fitting"),
        ) if active and not selection[option]]
        if needed:
            st.caption("Needed for your selection: " + " and ".join(needed) +
                       ". These steps run without adding their own charts or tables to the ZIP.")


def _section(number: int, title: str, caption: str | None = None):
    st.markdown("---")
    st.markdown(f"## {number}. {title}")
    if caption:
        st.caption(caption)


def _raw_capabilities(request):
    """Assess *all* reviewed rows, not just the first 20 kept for the mapping editor."""
    cache = "_full_input_profile"
    enabled = st.session_state.get("full-time-filter", DEFAULT_CONFIG["enable_time_filter"])
    cutoff = st.session_state.get("full-cutoff-year") if enabled else None
    chosen = st.session_state.get("full-citation-source", "primary")
    identity = (request.signature, enabled, cutoff or datetime.now().year, chosen)
    if cache not in st.session_state or st.session_state[cache][0] != identity:
        # A failed switch must not leave the previous profile paired with a
        # different collection's review (or bypass duplicate review on return).
        st.session_state.pop(cache, None)
        plan = request.plan()
        data, _, _ = harmonize(plan["selected"])
        data = apply_time_filter(data, enabled, cutoff)
        if data.empty:
            raise ValueError("No papers remain. Check the collection year in Analysis settings.")
        observations = data[["Primary Database", "Cited by"]].rename(columns={"Primary Database": "Database"})
        providers = observed_sources(observations)
        if chosen in providers:
            data["Cited by"] = data["Cited by"].where(data["Primary Database"].eq(chosen))
        profile = identity, dataset_readiness(data), providers, batch_profile(data)
        del data
        request.duplicate_preview("full", plan)
        st.session_state[cache] = profile
    return st.session_state[cache][1:]


def render_full_workflow():
    st.title("Full workflow")
    st.write("Choose reports and maps to download with your prepared dataset in one ZIP.")

    _section(1, "Choose a dataset")
    current_ingestion = st.session_state.get("ingestion_results")
    options = []
    if current_ingestion is not None:
        options.append("Reuse the current dataset")
    options.append("Upload bibliographic exports")
    source_choice = st.radio("Workflow starting point", options, horizontal=True, key="full-workflow-source")

    ingestion_result = current_ingestion if source_choice.startswith("Reuse") else None
    report, providers, profile = None, (), None
    request = None
    decisions = None
    review_complete = True
    if ingestion_result is not None:
        st.success(f"From Data ingestion: {len(ingestion_result['processed_data']):,} documents.")
        report = ingestion_result.get("readiness")
        linked = ingestion_result.get("linked_tables", {})
        providers = observed_sources(linked.get("citation_observations"))
        # Reuse the short list of years and subject systems across widget reruns.
        identity = (st.session_state.get("ingestion_result_signature"), id(ingestion_result["processed_data"]))
        cached = st.session_state.get("_full_ingestion_profile")
        if cached is None or cached[0] != identity:
            cached = identity, batch_profile(ingestion_result["processed_data"], linked)
            st.session_state["_full_ingestion_profile"] = cached
        profile = cached[1]
    else:
        request = render_import_review("full")
        if request:
            try:
                report, providers, profile = _raw_capabilities(request)
                key, preview = request.duplicate_preview("full")
                if preview and preview["warning"]:
                    st.warning(preview["warning"])
                if preview and not preview["pairs"].empty:
                    decisions = render_duplicate_review(preview, key=key)
                    review_complete = len(decisions) == len(preview["pairs"])
            except ValueError as exc:
                st.error(str(exc))
                request = None
    citation_source = render_citation_source("full-citation-source", providers)
    if ingestion_result is not None and citation_source not in {"primary", "comparison"}:
        projected = citation_view(ingestion_result["processed_data"], linked["citation_observations"], citation_source)
        report = dataset_readiness(projected, linked)
        del projected
    if report is not None:
        with st.expander("Dataset readiness"):
            if request:
                st.caption("Coverage before merging duplicates. The ZIP includes coverage for the final dataset.")
            st.dataframe(readiness_for_display(report), hide_index=True, width="stretch")
    blocked = limitations(report)
    blocked.update(extra_limitations(profile, blocked))

    _section(2, "Select reports",
             "Clear the selection to choose individual reports.")
    selection, missing_scopes = _output_choices(blocked)
    valid_selection = not missing_scopes
    if missing_scopes:
        st.warning("Choose at least one publication scope for " + ", ".join(missing_scopes) +
                   ", or remove the region from the selection.")
    _section(3, "Analysis settings")
    fw_left, fw_mid, fw_right = st.columns(3)
    default_year = int(DEFAULT_CONFIG["collection_year"] or datetime.now().year)
    if ingestion_result is not None:
        # These records have already passed ingestion. Only the citation
        # annualization year can change without loading the raw exports again.
        enable_time_filter = bool(ingestion_result.get("config", {}).get("enable_time_filter", False))
        fw_left.markdown("**Publication years**")
        fw_left.caption("Kept as in the completed ingestion. Choose raw uploads to change the year filter.")
        citation_year = fw_mid.number_input(
            "Citation annualization cutoff year", min_value=1900, max_value=datetime.now().year + 5,
            value=default_year, disabled=not selection["run_corpus"], key="full-citation-year",
            help="Used for citation rates in Corpus and production trends. It does not exclude any records.",
        )
        collection_year = int(citation_year) if selection["run_corpus"] else None
    else:
        enable_time_filter = fw_left.checkbox(
            "Exclude collection year and later",
            value=bool(DEFAULT_CONFIG["enable_time_filter"]), key="full-time-filter",
        )
        year = fw_mid.number_input(
            "Collection / cutoff year", min_value=1900, max_value=datetime.now().year + 5,
            value=default_year, disabled=not enable_time_filter, key="full-cutoff-year",
            help="Also used to annualize citations. Without the year filter, citation rates use the current year.",
        )
        collection_year = int(year) if enable_time_filter else None
    top_n = fw_right.number_input(
        "Ranking size", min_value=5, max_value=50,
        value=int(DEFAULT_CONFIG["top_n"]), key="full-top-n", disabled=not selection["run_corpus"],
    )
    net_left, net_mid, net_right = st.columns(3)
    min_papers = net_left.number_input(
        "Minimum papers for impact rankings", min_value=1, max_value=100,
        value=int(DEFAULT_CONFIG["min_source_papers"]), key="full-min-papers",
        disabled=not (selection["run_corpus"] or selection["run_geographic"] or selection["country_case_studies"]),
    )
    institutional_top_n = net_mid.number_input(
        "Institutions in standard network plots", min_value=5, max_value=100,
        value=int(DEFAULT_CONFIG["institutional_top_n_plot"]),
        key="full-institutional-top-n", disabled=not (selection["institutional_networks"] or selection["run_topic_institutional"]),
    )
    max_institutions = net_right.number_input(
        "Maximum institutions per paper", min_value=2, max_value=500,
        value=int(DEFAULT_CONFIG["max_institutions_per_paper"]),
        key="full-max-institutions",
        disabled=not (selection["institutional_networks"] or selection["run_topic_institutional"]
                      or selection["regional_networks"] or
                      {"partnerships", "database_sensitivity", "diversity"}.intersection(selection["discovery_reports"])),
    )

    valid_selection = extra_settings(selection, profile, blocked) and valid_selection
    plan = workflow_plan({**DEFAULT_CONFIG, **selection}) if valid_selection else None
    if not valid_selection and not missing_scopes:
        st.info("Review the highlighted report settings before running the workflow.")
    lexical_config = {}
    if plan and plan.thematic:
        with st.expander("Vocabulary and query exclusions"):
            available = VOCABULARY_SOURCES if ingestion_result is None else available_vocabulary_sources(
                ingestion_result["processed_data"], ingestion_result.get("linked_tables"),
            )
            sources = render_vocabulary_sources("full", available)
            valid_selection = valid_selection and sources != ()
            query_enabled = st.checkbox("Exclude retrieval vocabulary", key="full-exclude-query")
            query = st.text_area("Database search string", key="full-search-query", disabled=not query_enabled)
            settings, error = render_lexical_controls("full-lexical", query_enabled=query_enabled,
                                                       allow_comparison=selection["run_thematic_preprocessing"])
            if query_enabled and not query.strip():
                st.warning("Enter a search string or turn off query exclusion.")
                valid_selection = False
            valid_selection = valid_selection and not error
            minimum = st.number_input("Minimum papers per n-gram (0 = automatic)", 0, value=0, key="full-lex-min")
            maximum = st.slider("Maximum share of papers per n-gram", 0.01, 1.0,
                                value=DEFAULT_CONFIG["thematic_max_df"], key="full-lex-max")
            lexical_config = {f"thematic_{key}": value for key, value in settings.items()}
            lexical_config["thematic_vocabulary_sources"] = sources
            lexical_config.update(thematic_search_string=query if query_enabled else "",
                                  thematic_min_df=minimum or None, thematic_max_df=maximum)
    if lexical_config.get("thematic_ngram_mode") == "filtered_tokens" and uses_concepts(selection):
        st.warning("Concepts require words that occur together in the original text. "
                   "Choose “Adjacent in the source” under Vocabulary and query exclusions "
                   "or switch the selected reports to overlapping n-grams.")
        valid_selection = False
    if selection["run_term_map"]:
        with st.expander("Term map settings"):
            options = selection["term_map_config"]
            minimum = st.number_input("Minimum occurrences per map term (0 = automatic)", 0, value=0, key="full-map-min")
            options["min_occurrences"] = minimum or None
            options["max_doc_share"] = st.slider("Maximum share of papers per map term", 0.01, 1.0, 0.9, key="full-map-max")
            if options["term_source"] == "concepts":
                st.caption("The ZIP includes a vocabulary review showing which terms also occur outside each phrase.")
                options.update(concept_options("full-map"))
                try:
                    resolve_term_map_config(options)
                except ValueError as exc:
                    st.warning(str(exc))
                    valid_selection = False
            elif options["term_source"] in {"lexical", "raw_text"}:
                options["ngram_range"] = st.slider("Map phrase lengths (words)", 1, 4, (1, 1), key="full-map-range")
            elif options["term_source"] in {*KEYWORD_FIELDS, "noun_phrases"}:
                st.caption("These terms come from the source records, independently of lexical query exclusions.")
                rules = st.text_area("Map thesaurus (one label -> replacement per line)",
                                     key="full-map-thesaurus")
                try:
                    options["term_thesaurus"] = parse_thesaurus_text(rules, validate=resolve_map_thesaurus)
                except ValueError as exc:
                    st.error(str(exc))
                    valid_selection = False
    config = {
        "citation_source": citation_source,
        "enable_time_filter": bool(enable_time_filter),
        "collection_year": collection_year,
        "top_n": int(top_n), "min_source_papers": int(min_papers),
        "country_min_papers": int(min_papers),
        "institutional_top_n_plot": int(institutional_top_n),
        "max_institutions_per_paper": int(max_institutions),
        **selection, **lexical_config,
    }
    if ingestion_result is not None:
        input_signature = (
            "current-ingestion", len(ingestion_result["processed_data"]),
            tuple(ingestion_result["processed_data"].columns),
            st.session_state.get("ingestion_result_signature"),
        )
        can_run = valid_selection
    else:
        input_signature = ("raw-uploads", request.signature if request else None,
                           tuple(sorted((decisions or {}).items())))
        can_run = request is not None and valid_selection and review_complete
    workflow_signature = (input_signature, tuple((key, str(value)) for key, value in config.items()))

    _section(4, "Review and run")
    _run_preview(selection, plan)
    if not review_complete:
        st.info("Choose Merge records or Keep separate for each potential duplicate in section 1.")
    if st.button("Run selected workflow", type="primary", disabled=not can_run, key="run-all-workflow"):
        try:
            # Do not keep a previous master archive resident while creating its replacement.
            st.session_state.pop("full_workflow_results", None)
            st.session_state.pop("full_workflow_signature", None)
            gc.collect()
            with st.status("Running your workflow…", expanded=True) as status:
                def progress(stage, state, detail=""):
                    symbol = {"running": "⏳", "complete": "✅", "skipped": "⚠️"}.get(state, "•")
                    message = f"{symbol} **{stage}**"
                    if detail:
                        message += f" — {detail}"
                    status.write(message)

                result = run_chronotome(
                    import_plan=request.plan() if ingestion_result is None else None,
                    duplicate_decisions=decisions,
                    config=config, ingestion_result=ingestion_result,
                    progress_callback=progress,
                )
                status.update(label="Workflow finished", state="complete", expanded=False)
            st.session_state["full_workflow_results"] = result
            st.session_state["full_workflow_signature"] = workflow_signature
            st.success("Your workflow ZIP is ready. The manifest lists the results of each stage.")
        except (ValueError, KeyError) as exc:
            st.error(f"The complete workflow could not run: {exc}")
        except Exception as exc:
            st.error(f"An unexpected value stopped the complete workflow: {exc}")

    results = st.session_state.get("full_workflow_results")
    current = valid_selection and results is not None and st.session_state.get("full_workflow_signature") == workflow_signature
    if results is not None and not current:
        st.warning("The workflow input or settings changed. Run the workflow again to refresh the package.")
    if not current:
        return

    _section(5, "Workflow results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final documents", f"{results['metadata']['documents']:,}")
    c2.metric("Packaged files", f"{results['metadata']['packaged_files']:,}")
    completed = int((results["manifest"]["Status"] == "Complete").sum())
    c3.metric("Completed stages", f"{completed:,}")
    c4.metric("Memory after the run", f"{results['metadata']['final_rss_mb']:,.0f} MB")
    st.dataframe(results["manifest"], width="stretch", hide_index=True)
    comparison = results["metadata"].get("citation_comparison")
    if comparison:
        st.markdown("#### Citation coverage by source")
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.caption("The paper-by-paper comparison is in 01_ingestion/citation_comparison.xlsx.")
    readiness = results["metadata"].get("analysis_readiness")
    if readiness:
        with st.expander("Dataset readiness"):
            st.dataframe(readiness_for_display(readiness), hide_index=True, width="stretch")
    if results["warnings"]:
        with st.expander(f"Workflow warnings ({len(results['warnings'])})"):
            for warning in results["warnings"]:
                st.warning(warning)

    _section(6, "Downloads")
    st.download_button(
        "Download selected workflow results (ZIP)",
        results["exports"]["chronotome_complete_background_workflow.zip"],
        "chronotome_complete_background_workflow.zip", "application/zip", type="primary",
    )
    st.download_button(
        "Download workflow manifest (Excel)",
        results["exports"]["full_workflow_manifest.xlsx"],
        "full_workflow_manifest.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
