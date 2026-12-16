"""Guided Part 3 thematic-analysis module."""

from __future__ import annotations

import re
from uuid import uuid4

import pandas as pd
import streamlit as st

from chronotome_core import (
    run_advanced_thematic_analysis,
    run_final_topic_models, run_thematic_preprocessing, run_topic_model_evaluation,
)
from chronotome_core.runner import DEFAULT_CONFIG
from chronotome_core.term_variants import suggest_term_variants
from chronotome_core.vocabulary import available_vocabulary_sources, vocabulary_frame
from chronotome_core.thematic_bibliometrics import (
    DEFAULT_BLOCKLIST_PHRASES, DEFAULT_NOISE_LISTS,
    install_nltk_resources, thematic_resource_status,
)
from chronotome_ui.figure_controls import render_customizable_figure
from chronotome_ui.lexical_controls import render_lexical_controls
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.state import clear_discovery_state, clear_downstream_state, guided_handoff, workflow_blocker
from chronotome_ui.term_context import render_term_context
from chronotome_ui.vocabulary import render_vocabulary_sources, thematic_context_data
from chronotome_ui.wordcloud_preview import select_cloud_term
from chronotome_ui.topic_exploration import render_topic_agreement, render_topic_pairs


def _section(number: int, title: str, caption: str | None = None):
    st.markdown("---")
    st.markdown(f"## {number}. {title}")
    if caption:
        st.caption(caption)


def _parse_terms(text: str) -> set[str]:
    return {term.strip().lower() for term in re.split(r"[\n,;]+", text or "") if term.strip()}


def _review_term_variants(data: pd.DataFrame, dataset_signature, linked_tables, sources):
    """Scan once for this handoff. Only exceptions need a user decision."""
    review_key = "_thematic_term_variant_review"
    with st.expander("Singular and plural terms (automatic)"):
        st.caption(
            "Preprocessing groups matching forms such as “exoplanets” and “exoplanet” under the "
            "singular spelling. The original titles, abstracts and keywords stay unchanged."
        )
        review = st.session_state.get(review_key)
        identity = (dataset_signature, sources)
        if review is None or review["source"] != identity:
            with st.spinner("Looking for singular and plural forms in the corpus…"):
                texts = vocabulary_frame(data, linked_tables, sources)
                review = {"source": identity, "suggestions": suggest_term_variants(texts),
                          "excluded": [], "widget_scope": uuid4().hex}
            st.session_state[review_key] = review
        suggestions = review["suggestions"]
        if suggestions.empty:
            st.info("No likely pairs with both forms present were found in this corpus.")
            return {}, suggestions

        options = list(suggestions[["Plural", "Singular"]].itertuples(index=False, name=None))
        scope = review["widget_scope"]
        selection_key = f"thematic-variant-exceptions-{scope}"
        if selection_key not in st.session_state:
            st.session_state[selection_key] = review["excluded"]
        excluded = st.multiselect(
            "Pairs to keep separate", options,
            format_func=lambda pair: f"{pair[0]} / {pair[1]}",
            key=selection_key, placeholder="No exceptions — merge all detected pairs",
            help="Add a pair to keep both spellings. Remove it from this list to merge it again.",
        )
        review["excluded"] = excluded
        excluded_set = set(excluded)
        merges = dict(pair for pair in options if pair not in excluded_set)
        st.caption(f"On the next preprocessing run: {len(merges):,} to merge · "
                   f"{len(excluded):,} to keep separate. Counts below are from the original text.")
        actions = ["Keep separate" if pair in excluded_set else "Merge" for pair in options]
        st.dataframe(suggestions.assign(Action=actions), width="stretch", hide_index=True, height=240)
        inspect = st.selectbox(
            "Compare original wording before merging", options, index=None,
            placeholder="Choose a pair to read examples", format_func=lambda pair: f"{pair[0]} / {pair[1]}",
            key=f"thematic-inspect-variants-{scope}",
        )
        if inspect:
            texts = vocabulary_frame(data, linked_tables, sources)
            for column, form in zip(st.columns(2), inspect):
                with column:
                    render_term_context(texts, form, key=f"thematic-review-{form}", papers=data)
        return merges, suggestions


def _render_figure(result: dict, basename: str, prefix: str, *, svg_preview=None):
    exports = result["exports"]
    figure = result.get("figures", {}).get(basename)
    render_customizable_figure(exports, basename, prefix, figure=figure, svg_preview=svg_preview)


def _ngram_preview(result, table_key, figure_name, term_merges):
    table = result["tables"][table_key]
    st.dataframe(table.head(30), width="stretch", hide_index=True, column_config={
        "ngram": "Term or phrase", "count": "Occurrences (TF)", "document_frequency": "Papers (DF)",
        "prevalence_pct": st.column_config.NumberColumn("Papers (%)", format="%.2f%%"),
        "n_tokens": "Words",
    })
    regions = getattr(result.get("figures", {}).get(figure_name), "_chronotome_cloud_regions", ())
    prefix = f"thematic-{figure_name}"
    key = f"{prefix}-context-{id(result)}"
    selected = None

    def show_cloud(svg):
        nonlocal selected
        selected = select_cloud_term(svg, regions, key=key)

    if regions:
        st.caption("Select a word or phrase to read its original context. Select it again to close.")
    _render_figure(result, figure_name, prefix, svg_preview=show_cloud if regions else None)
    if not regions and not table.empty:
        selected = st.selectbox(
            "Inspect a word or phrase", table["ngram"].head(150), index=None, key=key,
        )
    if selected:
        render_term_context(thematic_context_data(result), selected, key=key, term_merges=term_merges,
                            papers=result["data"],
                            surface_forms=result.get("term_surface_forms"),
                            phrase_aliases=result.get("term_phrase_aliases"), use_processed=True)


def _stage_downloads(result: dict, archive: str, workbook: str, prefix: str):
    left, right = st.columns(2)
    left.download_button("Download results (ZIP)", result["exports"][archive], archive,
                         "application/zip", key=f"{prefix}-zip")
    right.download_button("Download tables (Excel)", result["exports"][f"Results/{workbook}"], workbook,
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{prefix}-xlsx")


def _render_query_sensitivity(tables: dict):
    if "query_sensitivity_terms" not in tables:
        return
    with st.expander("What changed when the search terms were excluded?", expanded=True):
        st.caption("Before and after use the same papers and vocabulary settings. A negative "
                   "change means fewer occurrences, papers or links after exclusion. Changes in "
                   "prevalence are in percentage points.")
        st.dataframe(tables["query_sensitivity_summary"], width="stretch", hide_index=True, column_config={
            "papers": "Papers", "eligible_terms_before": "Terms before", "eligible_terms_after": "Terms after",
            "eligible_in_both": "Terms in both", "terms_in_link_comparison": "Terms compared for links",
            "observed_links_before": "Links before", "observed_links_after": "Links after",
            "links_with_changed_paper_counts": "Links with changed counts",
        })
        terms = tables["query_sensitivity_terms"]
        links = tables["query_sensitivity_links"]
        changed_terms = ((terms["tf_change"] != 0) | (terms["df_change"] != 0)
                         | (terms["eligible_before"] != terms["eligible_after"]))
        changed_links = links["change"] != 0
        if not changed_terms.any():
            st.caption("No differences among the terms compared.")
        else:
            st.markdown("##### Terms with the largest changes")
            top = terms.loc[changed_terms, "df_change"].abs().nlargest(30).index
            st.dataframe(terms.loc[top], width="stretch", hide_index=True, column_config={
                "ngram": "Term or phrase", "tf_before": "Occurrences before", "tf_after": "Occurrences after",
                "tf_change": "Change in occurrences", "df_before": "Papers before", "df_after": "Papers after",
                "df_change": "Change in papers", "prevalence_before_pct": "Papers before (%)",
                "prevalence_after_pct": "Papers after (%)", "prevalence_change_pp": "Change (pp)",
                "eligible_before": "In vocabulary before", "eligible_after": "In vocabulary after",
            })
        st.markdown("##### Shared papers between terms")
        st.caption("Links count papers containing both terms, once per paper. The comparison uses the "
                   "30 most widespread terms before and after exclusion, up to 60 distinct terms.")
        if not changed_links.any():
            st.caption("No link counts changed among the selected terms.")
        else:
            top = links.loc[changed_links, "change"].abs().nlargest(30).index
            st.dataframe(links.loc[top], width="stretch", hide_index=True, column_config={
                "term_1": "First term", "term_2": "Second term", "papers_before": "Papers before",
                "papers_after": "Papers after", "change": "Change in papers",
            })
        st.caption("The ZIP includes the comparison tables.")


def render_thematic_analysis():
    st.title("Thematic analysis")
    data, dataset_signature, source = guided_handoff("Thematic analysis")
    if data is None:
        st.info("Complete entity resolution before running thematic analysis.")
        return
    linked_tables = st.session_state.get("ingestion_results", {}).get("linked_tables")
    available = available_vocabulary_sources(data, linked_tables)
    st.caption(f"{len(data):,} publications from {source} · {len(available)} text fields available")
    if not available:
        st.error("No thematic text fields were detected.")
        return
    _section(1, "Text and keyword sources", "Choose which fields to include in term counts, word clouds and topic models.")
    sources = render_vocabulary_sources("thematic", available)
    if sources == ():
        return

    status = thematic_resource_status()
    if not status["nltk_package"]:
        st.warning("NLTK is not installed. Install the package requirements to use NLTK text processing.")
    elif not all(status.values()):
        missing = [label for label, key in (("WordNet", "wordnet"), ("stopwords", "stopwords"),
                                            ("tokenizer", "punkt"), ("part-of-speech tagger", "tagger"))
                   if not status[key]]
        st.caption("Basic text cleaning is available. For linguistic processing, download the missing "
                   "NLTK resources: " + ", ".join(missing) + ".")
        if st.button("Download or repair NLTK resources", key="thematic-nltk-download"):
            try:
                with st.spinner("Downloading NLTK language resources…"):
                    repaired = install_nltk_resources()
                if all(repaired.values()):
                    st.success("NLTK resources are ready.")
                    st.rerun()
                else:
                    st.warning("Some NLTK resources are unavailable. Chronotome will use regex-based text processing.")
            except Exception as exc:
                st.error(f"NLTK resources could not be downloaded: {exc}")
    else:
        st.caption("NLTK language resources are available for tokenization, tagging and lemmatization.")

    _section(2, "Vocabulary and counting rules",
             "These settings leave the original titles, abstracts and keywords intact.")
    remove_search_terms = st.toggle(
        "Remove database search terms from the thematic vocabulary", value=False,
        key="thematic_remove_search_terms_v2",
    )
    search_string = st.text_area(
        "Database search string", value="", height=150, key="thematic_search_string_v2",
        placeholder='Example: ("exoplanet*" OR "planetary transit*") AND ("machine learning" OR "AI")',
        disabled=not remove_search_terms,
    )
    lexical_options, lexical_error = render_lexical_controls("thematic-lexical", query_enabled=remove_search_terms)
    if st.button("Restore all default noise lists", key="thematic-reset-noise"):
        for category in DEFAULT_NOISE_LISTS:
            st.session_state.pop(f"thematic_noise_{category}", None)
        st.session_state.pop("thematic_blocklist", None)
        st.rerun()
    noise_lists = {}
    for category, defaults in DEFAULT_NOISE_LISTS.items():
        with st.expander(f"{category} ({len(defaults)} defaults)"):
            value = st.text_area(
                f"{category} terms", value="\n".join(sorted(defaults)), height=220,
                key=f"thematic_noise_{category}", label_visibility="collapsed",
            )
            noise_lists[category] = _parse_terms(value)
            st.caption(f"Active terms in this category: {len(noise_lists[category]):,}")
    with st.expander(f"Excluded phrases ({len(DEFAULT_BLOCKLIST_PHRASES)} defaults)"):
        block_text = st.text_area(
            "Exclude the whole phrase from the analysis text", value="\n".join(sorted(DEFAULT_BLOCKLIST_PHRASES)),
            height=150, key="thematic_blocklist", help="One phrase per line. Its words can still occur elsewhere.",
        )
        blocklist = _parse_terms(block_text)

    try:
        term_merges, variant_candidates = _review_term_variants(data, dataset_signature, linked_tables, sources)
    except ValueError as exc:
        st.warning(str(exc))
        return

    st.markdown("### Term frequency limits")
    ng_left, ng_mid, ng_right = st.columns(3)
    automatic_min_df = ng_left.checkbox("Automatic minimum papers per term", value=True, key="thematic_auto_min_df",
                                        help="At least 5 papers or 1% of the corpus (rounded down), "
                                             "whichever is larger, capped at the corpus size.")
    manual_min_df = ng_mid.number_input(
        "Minimum papers per term", min_value=1, max_value=max(1, len(data)),
        value=min(2, len(data)), disabled=automatic_min_df, key="thematic_min_df",
    )
    ngram_max_df = ng_right.slider(
        "Maximum share of papers per term", 0.01, 1.00, float(DEFAULT_CONFIG["thematic_max_df"]), 0.01,
        key="thematic_ngram_max_df",
    )
    with st.expander("Topic-model vectorizer settings", expanded=False):
        model_left, model_right = st.columns(2)
        model_min_df = model_left.number_input(
            "Topic-model minimum document frequency", 1, 100,
            int(DEFAULT_CONFIG["topic_model_min_df"]), key="thematic_model_min_df",
        )
        model_max_df = model_right.slider(
            "Topic-model maximum document share", 0.50, 1.00, 0.95, 0.01,
            key="thematic_model_max_df",
        )

    settings_signature = (
        "thematic-v5", dataset_signature, sources, bool(remove_search_terms), search_string if remove_search_terms else "",
        lexical_options["ngram_mode"], lexical_options["ranking"], lexical_options["query_mode"],
        lexical_options["protected_phrases"], tuple(sorted(lexical_options["thesaurus"].items())),
        lexical_options["compare_query"],
        tuple((category, tuple(sorted(values))) for category, values in noise_lists.items()),
        tuple(sorted(blocklist)), None if automatic_min_df else int(manual_min_df), float(ngram_max_df),
        # Candidates are fixed for this handoff. Only user exceptions change the cleaned text.
        tuple(sorted(plural for plural in variant_candidates["Plural"] if plural not in term_merges)),
    )
    _section(3, "Lexical analysis: term frequencies and word clouds",
             "Here, “artificial intelligence” counts toward both words and the phrase. "
             "To count the phrase as one concept, continue to VOS term mapping after preprocessing.")
    with st.container():
        if st.button("Run text preprocessing and n-gram analysis", type="primary",
                     disabled=bool(lexical_error) or (remove_search_terms and not search_string.strip()),
                     key="run-thematic-preprocessing"):
            try:
                with st.spinner("Preprocessing text, extracting n-grams, and rendering word clouds…"):
                    result = run_thematic_preprocessing(
                        data, search_string if remove_search_terms else "", noise_lists, blocklist,
                        min_df=None if automatic_min_df else int(manual_min_df), max_df=float(ngram_max_df),
                        term_merges=term_merges, variant_candidates=variant_candidates,
                        vocabulary_sources=sources, linked_tables=linked_tables,
                        **lexical_options,
                    )
                    clear_downstream_state("thematic")
                    st.session_state["thematic_preprocessing_results"] = result
                    st.session_state["thematic_preprocessing_signature"] = settings_signature
                    st.session_state.pop("topic_evaluation_results", None)
                    st.session_state.pop("final_topic_model_results", None)
                st.success("Text preprocessing and n-gram analysis complete.")
            except (ValueError, KeyError) as exc:
                st.error(f"Thematic preprocessing could not run: {exc}")
            except Exception as exc:
                st.error(f"An unexpected text value stopped preprocessing: {exc}")
    preprocessing = st.session_state.get("thematic_preprocessing_results")
    pre_current = (preprocessing is not None and not lexical_error
                   and st.session_state.get("thematic_preprocessing_signature") == settings_signature)
    if preprocessing and not pre_current:
        st.warning("The dataset or text-cleaning settings changed. Rerun preprocessing before modelling topics.")
    if pre_current:
        for warning in preprocessing["warnings"]: st.warning(warning)
        c1, c2, c3 = st.columns(3)
        c1.metric("Preprocessing method", preprocessing["preprocessing_method"])
        c2.metric("Query exclusions specified", f"{len(preprocessing['search_terms']):,}")
        c3.metric("Minimum document frequency", preprocessing["min_df"])
        with st.expander("Extracted query terms"):
            st.write(", ".join(preprocessing["search_terms"]) or "None")
        preview_cols = [column for column in ("Title", "Processed_Text") if column in preprocessing["data"]]
        st.dataframe(preprocessing["data"][preview_cols].head(20), width="stretch", hide_index=True)
        _render_query_sensitivity(preprocessing["tables"])
        st.caption("Term frequency counts mentions. Document frequency counts each paper once per term. "
                   "Prevalence uses all papers, including those without usable text.")
        for label, key, figure in (
            ("Unigrams", "unigram_frequency", "wordcloud_unigrams"),
            ("Bigrams", "bigram_frequency", "wordcloud_bigrams"),
            ("Trigrams", "trigram_frequency", "wordcloud_trigrams"),
            ("Quadgrams", "quadgram_frequency", "wordcloud_quadgrams"),
            ("Combined n-grams", "combined_ngram_frequency", "wordcloud_combined_ngrams"),
        ):
            # Context rows belong to this cloud. Opening them must not move later
            # component iframes to different positions in Streamlit's element tree.
            with st.container():
                st.markdown(f"#### {label}")
                _ngram_preview(preprocessing, key, figure, term_merges)
        _stage_downloads(preprocessing, "chronotome_thematic_preprocessing_outputs.zip",
                         "thematic_preprocessing_tables.xlsx", "thematic-pre")

    _section(4, "LDA and NMF topics over time",
             "Run LDA and NMF to study topics over time. Chronotome selects the highest-coherence "
             "candidate for each model. Skip this step if you only need lexical frequencies or a term map.")
    option_left, option_right = st.columns(2)
    bin_duration = option_left.number_input(
        "Time-bin width (years)", 1, 25, int(DEFAULT_CONFIG["topic_bin_duration"]),
        key="thematic-bin-duration",
    )
    top_words = option_right.number_input("Terms retained per topic", 5, 30, 15, key="thematic-top-words")
    candidate_k = tuple(DEFAULT_CONFIG["topic_k_values"])
    modeling_signature = (
        settings_signature, candidate_k, int(model_min_df), float(model_max_df),
        int(bin_duration), int(top_words),
    )
    if st.button("Run automatic topic modeling and evolution", type="primary", disabled=not pre_current,
                 key="run-automatic-topic-modeling"):
        try:
            with st.spinner("Evaluating candidate models, selecting optimal k, and training final LDA/NMF models…"):
                evaluation = run_topic_model_evaluation(
                    preprocessing["data"], candidate_k,
                    min_df=int(model_min_df), max_df=float(model_max_df),
                )
                final = run_final_topic_models(
                    preprocessing["data"], evaluation["best_k"], evaluation["best_nmf_k"],
                    bin_duration=int(bin_duration), top_words=int(top_words),
                    min_df=int(model_min_df), max_df=float(model_max_df),
                )
                st.session_state["topic_evaluation_results"] = evaluation
                st.session_state["final_topic_model_results"] = final
                st.session_state["_thematic_fit_id"] = uuid4().hex
                clear_discovery_state()
                st.session_state["thematic_model_dataset_signature"] = dataset_signature
                st.session_state["automatic_topic_model_signature"] = modeling_signature
                st.session_state.pop("advanced_thematic_results", None)
                st.session_state.pop("institutional-topic-cache", None)
            st.success("Automatic topic selection and final model training complete.")
        except (ValueError, KeyError) as exc:
            st.error(f"Automatic topic modeling could not run: {exc}")
        except Exception as exc:
            st.error(f"An unexpected value stopped topic modeling: {exc}")
    evaluation = st.session_state.get("topic_evaluation_results")
    final = st.session_state.get("final_topic_model_results")
    final_current = (
        pre_current and evaluation is not None and final is not None
        and st.session_state.get("automatic_topic_model_signature") == modeling_signature
    )
    if final_current:
        fit_key = st.session_state.get("_thematic_fit_id", str(id(final["data"])))
        for warning in evaluation["warnings"] + final["warnings"]:
            st.warning(warning)
        c1, c2, c3 = st.columns(3)
        c1.metric("Automatically selected LDA k", evaluation["best_k"])
        c2.metric("Automatically selected NMF k", evaluation["best_nmf_k"])
        c3.metric("Coherence method", evaluation["coherence_method"])
        st.markdown("#### LDA topics over time")
        _render_figure(final, "Topic_Evolution_Proportion", "thematic-final-proportion")
        _render_figure(final, "Topic_Publication_Trends", "thematic-final-lda-counts")
        st.markdown("#### NMF topics over time")
        _render_figure(final, "NMF_Topic_Trends", "thematic-final-nmf-counts")
        render_topic_agreement(final, fit_key)
        with st.expander("Topic descriptions and article assignments"):
            st.markdown("##### LDA topic descriptions")
            st.dataframe(final["tables"]["lda_topic_descriptions"], width="stretch", hide_index=True)
            st.markdown("##### NMF topic descriptions")
            st.dataframe(final["tables"]["nmf_topic_descriptions"], width="stretch", hide_index=True)
            st.dataframe(final["tables"]["article_topic_assignments"], width="stretch", hide_index=True)
            audit = final["tables"].get("topic_document_audit")
            if audit is not None:
                unassigned = ~audit["LDA_Topic_Assigned"] | ~audit["NMF_Topic_Assigned"]
                if unassigned.any():
                    st.caption("Papers without an assignment stay in the corpus. Download the final model tables for the complete topic eligibility audit.")
                    st.dataframe(audit.loc[unassigned].head(20), width="stretch", hide_index=True)
        with st.expander("Automatic model-selection diagnostics and exports"):
            st.dataframe(evaluation["tables"]["topic_model_evaluation"], width="stretch", hide_index=True)
            _stage_downloads(evaluation, "chronotome_topic_evaluation_outputs.zip",
                             "topic_evaluation_tables.xlsx", "thematic-eval")
        _stage_downloads(final, "chronotome_final_topic_models_outputs.zip",
                         "final_topic_model_tables.xlsx", "thematic-final")
    elif final or evaluation:
        st.warning("Run topic modeling again to apply the new settings.")

    _section(5, "Topic overlap, citation impact and country specialization")
    st.markdown("#### Papers shared by two topics")
    model_col, threshold_col = st.columns(2)
    cooccurrence_model = model_col.radio(
        "Topic co-occurrence model", ("LDA", "NMF"), horizontal=True, key="thematic-pair-model",
    )
    is_nmf = cooccurrence_model == "NMF"
    cooccurrence_threshold = threshold_col.slider(
        "Minimum relative NMF weight" if is_nmf else "Minimum LDA topic probability",
        0.01, 0.50, 0.10, 0.01, key=f"thematic-cooccurrence-threshold-{cooccurrence_model}",
    )
    if is_nmf:
        st.caption("NMF uses each topic’s share of the paper’s reconstructed term weight, not a probability. "
                   "Both shares must be strictly above the selected value.")
    else:
        st.caption("Both LDA topic probabilities must be strictly above the selected value.")
    if final_current:
        render_topic_pairs(final, cooccurrence_model, float(cooccurrence_threshold), fit_key)
    else:
        st.caption("Run automatic topic modeling above to explore the papers.")
    st.markdown("#### Country specialization settings")
    advanced_middle, advanced_right = st.columns(2)
    min_country_documents = advanced_middle.number_input(
        "Minimum documents per country", 1, 500, 10, key="thematic-country-min-docs",
    )
    top_countries = advanced_right.number_input(
        "Countries in specialization heatmap", 1, 50, 20, key="thematic-top-countries",
    )
    advanced_signature = (
        modeling_signature, cooccurrence_model, float(cooccurrence_threshold), int(min_country_documents), int(top_countries),
    )
    can_export_advanced = final_current and (not is_nmf or "NMF_Relative_Weights" in final["data"])
    st.markdown(
        f"The report includes the **{cooccurrence_model} topic co-occurrence matrix** at your selected threshold. "
        "It uses each paper’s main **LDA topic** to compare average citation impact (MNCS), list the most-cited "
        "papers and show which topics each country publishes about more often than the corpus as a whole. "
        "Citation and country results depend on the data available."
    )
    if st.button("Run advanced thematic analyses", type="primary", disabled=not can_export_advanced,
                 key="run-advanced-thematic"):
        try:
            with st.spinner("Calculating topic impact, co-occurrence, most-cited papers, and specialization…"):
                advanced = run_advanced_thematic_analysis(
                    final["data"], cooccurrence_threshold=float(cooccurrence_threshold),
                    cooccurrence_model=cooccurrence_model,
                    min_country_documents=int(min_country_documents), top_countries=int(top_countries),
                    include_dataset=False,
                )
                advanced.pop("data", None)
                st.session_state["advanced_thematic_results"] = advanced
                st.session_state["advanced_thematic_signature"] = advanced_signature
            st.success("Topic results and downloads are ready.")
        except (ValueError, KeyError) as exc:
            st.error(f"Advanced thematic analysis could not run: {exc}")
        except Exception as exc:
            st.error(f"An unexpected value stopped advanced thematic analysis: {exc}")
    advanced = st.session_state.get("advanced_thematic_results")
    saved_settings = st.session_state.get("advanced_thematic_signature")
    # Changing the intersection model/threshold cannot change the other LDA indicators.
    advanced_current = (final_current and advanced is not None and saved_settings is not None
                        and len(saved_settings) == len(advanced_signature)
                        and saved_settings[0] == modeling_signature and saved_settings[-2:] == advanced_signature[-2:])
    exports_current = saved_settings == advanced_signature
    if advanced_current:
        for warning in advanced["warnings"]:
            st.warning(warning)
        st.markdown("#### Mean citation impact by LDA topic (MNCS)")
        st.caption(
            "Topic impact aggregates the corpus-internal year-normalized citation score; "
            "each defined paper score uses the mean citations of retained papers from the same publication year."
        )
        st.dataframe(advanced["tables"]["topic_citation_impact_mncs"], width="stretch", hide_index=True)
        if "Plots/topic_citation_impact_mncs.svg" in advanced["exports"]:
            _render_figure(advanced, "topic_citation_impact_mncs", "thematic-advanced-impact")
        if exports_current and "Plots/topic_cooccurrence_heatmap.svg" in advanced["exports"]:
            with st.expander(f"{cooccurrence_model} co-occurrence figure and downloads"):
                _render_figure(advanced, "topic_cooccurrence_heatmap", "thematic-advanced-cooccurrence")
                st.dataframe(advanced["tables"]["topic_cooccurrence_matrix"], width="stretch", hide_index=True)
        st.markdown("#### Most-cited paper in each LDA topic")
        most_cited = advanced["tables"]["most_cited_article_per_topic"]
        if most_cited.empty:
            st.caption("None of the assigned papers has a reported citation count.")
        else:
            st.caption("Only papers with reported citation counts are ranked. Check coverage in the topic table above.")
            st.dataframe(most_cited, width="stretch", hide_index=True)
        with st.expander("All articles by topic and citation"):
            st.dataframe(advanced["tables"]["all_articles_by_topic_and_citation"], width="stretch", hide_index=True)
        if "topic_country_activity_index" in advanced["tables"]:
            st.markdown("#### Country specialization by LDA topic (Activity Index)")
            st.dataframe(advanced["tables"]["topic_country_activity_index"], width="stretch", hide_index=True)
            _render_figure(advanced, "topic_country_specialization_heatmap", "thematic-advanced-country")
        if exports_current:
            _stage_downloads(advanced, "chronotome_advanced_thematic_outputs.zip",
                             "advanced_thematic_tables.xlsx", "thematic-advanced")
        else:
            st.caption("The interactive matrix reflects your current selection. Run advanced thematic analyses "
                       "again to export that model and threshold; the LDA indicators above are unchanged.")
    elif advanced:
        st.warning("The final model or advanced settings changed. Rerun advanced thematic analysis.")

    st.divider()
    st.markdown("#### Where next?")
    map_data, _, _ = guided_handoff("VOS term mapping")
    map_link, institutions_link = st.columns(2)
    if map_link.button("Continue to VOS term mapping", key="thematic-to-vos", disabled=map_data is None,
                       help="Run text preprocessing to unlock VOS term mapping." if map_data is None else None):
        navigate_to_page("VOS term mapping")
    if institutions_link.button("Continue to institutional networks", key="thematic-to-institutional",
                                disabled=bool(workflow_blocker("Institutional analysis"))):
        navigate_to_page("Institutional analysis")
