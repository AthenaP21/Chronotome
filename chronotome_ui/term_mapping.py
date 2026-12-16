"""Build an optional VOS term map from an existing Chronotome dataset."""

from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import streamlit as st

from chronotome_core.export import figure_svg, release_figures
from chronotome_core.term_mapping import (
    DEFAULT_TERM_MAP_CONFIG,
    MAX_TERM_MAP_TERMS,
    TERM_MAP_APPEARANCE_KEYS,
    TERM_MAP_PALETTES,
    TERM_SOURCE_LABELS,
    render_term_map_figure,
    resolve_term_map_config,
    restyle_term_map,
    review_concept_map,
    run_term_map,
)
from chronotome_core.map_term_sources import KEYWORD_FIELDS, SINGLE_TEXT_FIELDS, resolve_map_thesaurus
from chronotome_ui.concept_controls import concept_options, describe_map_units
from chronotome_ui.lexical_controls import parse_thesaurus_text
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.state import guided_handoff, page_label, workflow_blocker
from chronotome_ui.term_map_preview import render_interactive_map
from chronotome_ui.term_context import render_term_context
from chronotome_ui.vocabulary import thematic_context_data


_MAP_RENDER_REVISION = 5


def render_term_map_settings(prefix="vos", term_source="raw_text"):
    defaults = DEFAULT_TERM_MAP_CONFIG
    left, right = st.columns(2)
    automatic = left.checkbox("Automatic minimum term occurrences", True, key=f"{prefix}-auto-min")
    minimum = right.number_input(
        "Minimum term occurrences", 1, 1_000_000, 5, disabled=automatic, key=f"{prefix}-min",
    )
    left, right = st.columns(2)
    n_terms = left.number_input("Maximum terms", 3, MAX_TERM_MAP_TERMS, defaults["n_terms"], key=f"{prefix}-terms")
    max_doc_share = right.slider(
        "Maximum document share", 0.01, 1.0, defaults["max_doc_share"], 0.01, key=f"{prefix}-max-share",
        help="Exclude terms found in more than this fraction of all publications. For example, 0.90 means 90%.",
    )
    ngram_range = defaults["ngram_range"]
    if term_source in {"lexical", "raw_text"}:
        ngram_range = st.select_slider(
            "Words per term", [1, 2, 3, 4], value=ngram_range, key=f"{prefix}-ngrams",
        )
    config = {
        "min_occurrences": None if automatic else minimum,
        "n_terms": n_terms,
        "max_doc_share": max_doc_share,
        "ngram_range": ngram_range,
        "term_source": term_source,
    }
    if term_source == "concepts":
        config.update(concept_options(prefix))
    with st.expander("Counting and clusters"):
        left, right = st.columns(2)
        keyword_map = term_source in KEYWORD_FIELDS
        config["counting"] = left.selectbox(
            "Link counting", ["binary"] if keyword_map else ["binary", "full"],
            disabled=keyword_map, key=f"{prefix}-counting-words" if keyword_map else f"{prefix}-counting",
            format_func=lambda value: {"binary": "One per document", "full": "Frequency product"}[value],
            help="One per document counts a pair once per paper. Frequency product multiplies the two counts in each paper.",
        )
        config["normalization"] = right.selectbox(
            "Network normalization", ["association_strength", "fractionalization", "linlog_modularity", "none"],
            key=f"{prefix}-normalization",
            format_func=lambda value: value.replace("_", " ").capitalize(),
        )
        config["largest_component_only"] = st.checkbox(
            "Map the largest connected component", defaults["largest_component_only"], key=f"{prefix}-component",
        )
        left, right = st.columns(2)
        config["min_cluster_size"] = left.number_input(
            "Minimum cluster size", 1, MAX_TERM_MAP_TERMS, defaults["min_cluster_size"], key=f"{prefix}-cluster",
            help="Terms in clusters that remain below the minimum appear without a cluster.",
        )
        config["resolution"] = right.number_input(
            "Clustering resolution", min_value=0.01, max_value=100.0, value=defaults["resolution"],
            step=0.05, key=f"{prefix}-resolution",
        )
    if term_source in {*KEYWORD_FIELDS, "noun_phrases"}:
        with st.expander("Replace or exclude map labels"):
            rules = st.text_area(
                "One rule per line: original -> replacement", key=f"{prefix}-thesaurus",
                help="Match whole labels, ignoring case. Leave the replacement empty to exclude that label.",
                placeholder="CNN -> convolutional neural network\npreliminary result ->",
            )
            config["term_thesaurus"] = parse_thesaurus_text(rules, validate=resolve_map_thesaurus)
    return config


def _appearance_controls(settings: dict) -> dict:
    left, middle, right = st.columns(3)
    palettes = list(TERM_MAP_PALETTES)
    palette = left.selectbox(
        "Cluster palette", palettes, index=palettes.index(settings["palette"]),
        format_func=TERM_MAP_PALETTES.__getitem__, key="vos-style-palette",
    )
    saturation = middle.slider(
        "Color saturation (%)", 0, 100, round(settings["saturation"] * 100), 5,
        key="vos-style-saturation",
        help="0% uses grayscale. 100% uses the palette's original colors.",
    )
    label_scale = right.slider(
        "Label size (%)", 75, 200, round(settings["label_scale"] * 100), 5,
        key="vos-style-label-scale",
    )
    left, middle, right = st.columns(3)
    link_opacity = left.slider(
        "Link opacity (%)", 0, 100, round(settings["link_opacity"] * 100), 5,
        key="vos-style-link-opacity",
    )
    max_lines = middle.number_input(
        "Maximum links drawn", 0, 5000, settings["max_lines"], key="vos-style-max-lines",
        help="The network download includes all retained links.",
    )
    node_weights = ["Occurrences", "Total link strength", "Links"]
    weight = right.selectbox(
        "Node size", node_weights, index=node_weights.index(settings["weight"]), key="vos-style-weight",
    )
    left, right = st.columns(2)
    max_label_length = left.number_input(
        "Maximum characters per label", 5, 200, settings["max_label_length"], key="vos-style-label-length",
        help="Only the figure labels are shortened. The VOSviewer files keep the full terms.",
    )
    shaded_nodes = right.checkbox(
        "Shaded nodes", settings["gradient_circles"], key="vos-style-shaded-nodes",
    )
    return {
        "palette": palette, "saturation": saturation / 100, "label_scale": label_scale / 100,
        "link_opacity": link_opacity / 100, "max_lines": max_lines, "weight": weight,
        "max_label_length": max_label_length, "gradient_circles": shaded_nodes,
    }


def _mapping_settings_signature(settings: dict) -> str:
    return json.dumps({key: value for key, value in settings.items()
                       if key not in TERM_MAP_APPEARANCE_KEYS}, sort_keys=True)


def _styled_preview(result: dict, settings: dict, signature: tuple) -> bytes:
    """Redraw the existing nodes and links and keep only the latest live SVG."""
    preview = st.session_state.get("term_mapping_preview")
    if preview is None or preview[0] != signature:
        tables = result["tables"]
        figure, _ = render_term_map_figure(tables["terms"], tables["links"], settings)
        try:
            preview = (signature, figure_svg(figure))
        finally:
            release_figures([figure])
        st.session_state["term_mapping_preview"] = preview
    return preview[1]


def _keep_preview(result: dict) -> None:
    result.pop("figures", None)
    result["exports"] = {
        name: result["exports"][name] for name in (
            "term_map.svg", "term_map_tables.xlsx", "chronotome_term_map_outputs.zip",
        )
    }
    result["map_render_revision"] = _MAP_RENDER_REVISION


def _vosviewer_downloads(exports):
    st.subheader("Open in VOSviewer")
    st.caption("In VOSviewer, choose File → Open and select the map and network TXT files together. "
               "The map contains the terms and their positions. The network contains all links, "
               "including those hidden in the preview. For VOSviewer Online, open the JSON file on its own.")
    with ZipFile(BytesIO(exports["chronotome_term_map_outputs.zip"])) as archive:
        for column, (label, name, mime) in zip(st.columns(3), (
            ("Map (TXT)", "vos_term_map_map.txt", "text/plain"),
            ("Network (TXT)", "vos_term_map_network.txt", "text/plain"),
            ("VOSviewer Online (JSON)", "vos_term_map.json", "application/json"),
        )):
            column.download_button(label, archive.read(name), name, mime, key=f"vos-file-{name}")


def render_term_mapping():
    st.title("VOS term mapping")
    data, stage_signature, _ = guided_handoff("VOS term mapping")
    if data is None:
        st.info("Prepare the text in Thematic analysis first.")
        return
    st.caption("Each link connects terms found in the same paper. Chronotome selects the terms and uses "
               "the VOS layout and Leiden clustering. [VOSviewer](https://www.vosviewer.com/) was developed by "
               "[Nees Jan van Eck and Ludo Waltman](https://doi.org/10.1007/s11192-009-0146-3) at CWTS, Leiden University.")
    _term_map(data, stage_signature)
    st.divider()
    st.markdown("#### Where next?")
    destination = "Institutional analysis"
    if st.button(page_label(destination), key="vos-to-institutional", disabled=bool(workflow_blocker(destination))):
        navigate_to_page(destination)


def _show_concept_review(review, total, *, preview=False):
    if not total:
        st.caption("No retained phrases overlap with shorter terms at these settings.")
        return
    st.caption(
        "Inside and outside count papers where the shorter term occurs within this phrase or elsewhere. "
        "A paper can count in both columns. Independent counts papers where the term still contributes "
        "after all phrases are resolved. To split a phrase, copy its normalized form into Phrases to split."
    )
    if total > 2_000:
        st.caption(f"Showing 2,000 of {total:,} rows. The map ZIP includes the complete review.")
    st.dataframe(review.head(2_000).rename(columns={
        "term": "Shorter term", "phrase": "Normalized phrase", "label": "Phrase",
        "documents": "Papers with term", "inside_phrase": "Inside", "outside_phrase": "Outside",
        "independent_documents": "Independent", "recommendation": "Recommendation",
    }), hide_index=True, width="stretch", key="vos-review-preview" if preview else "vos-review-table")


def _review_vocabulary(data, vocabulary, settings, config, signature):
    preview = st.session_state.get("concept_review_preview")
    if preview is not None and preview[0] != signature:
        st.session_state.pop("concept_review_preview")
        preview = None
    requested = st.button("Review vocabulary", key="vos-review", help="Check phrase overlaps without building the network.")
    if requested and preview is None:
        try:
            with st.spinner("Checking where terms occur…"):
                review = review_concept_map(data, lexical_vocabulary=vocabulary, lexical_settings=settings, config=config)
            preview = (signature, review.head(2_000).copy(), len(review))
            st.session_state["concept_review_preview"] = preview
        except ValueError as exc:
            st.warning(str(exc))
    if preview is not None:
        _show_concept_review(preview[1], preview[2], preview=True)


def _term_map(data, stage_signature):
    text_fields = [
        name for name in SINGLE_TEXT_FIELDS
        if name in data
    ]
    if not text_fields:
        st.info("This dataset has no title, abstract, keywords, or processed text to map.")
        return
    preprocessing = st.session_state["thematic_preprocessing_results"]
    vocabulary = preprocessing.get("lexical_vocabulary")
    if vocabulary is None:
        frequency = preprocessing.get("tables", {}).get("combined_ngram_frequency")
        if frequency is not None:
            vocabulary = frequency["ngram"]
    sources = []
    if "Lexical_Segments" in data and vocabulary is not None:
        sources.extend(("concepts", "lexical"))
    # Keep a single-field option for exploratory or already preprocessed inputs.
    sources.append("raw_text")
    sources.extend(key for key, fields in KEYWORD_FIELDS.items() if any(field in data for field in fields))
    if "Title" in data or "Abstract" in data:
        sources.append("noun_phrases")
    term_source = st.selectbox("Terms to connect", sources, format_func=TERM_SOURCE_LABELS.__getitem__,
                               key="vos-term-source")
    retained = term_source in {"concepts", "lexical"}
    lexical_settings = preprocessing.get("lexical_settings") if retained else None
    text_column = "Processed_Text"
    if term_source == "raw_text":
        text_column = st.selectbox(
            "Text field", text_fields, key="vos-text",
            format_func=lambda value: "Processed text" if value == "Processed_Text" else value,
        )
        st.caption("Count phrases in this field without applying the term frequency thresholds from Thematic analysis.")
    elif retained:
        describe_map_units(term_source)
        if term_source == "concepts" and (lexical_settings or {}).get("ngram_mode") == "filtered_tokens":
            st.info("For concept mapping, rerun Thematic analysis with “Adjacent in the source” "
                    "or switch to overlapping n-grams above to use the current vocabulary.")
            return
    elif term_source == "noun_phrases":
        st.caption("Chronotome extracts noun phrases from English titles and abstracts. It uses the original "
                   "wording without thematic exclusions or VOSviewer’s relevance filter.")
    else:
        st.caption("Count each complete keyword once per paper. Exclusions from Thematic analysis do not apply.")
    try:
        config = resolve_term_map_config(render_term_map_settings(term_source=term_source))
    except ValueError as exc:
        st.warning(str(exc))
        return
    signature = (stage_signature, text_column, _mapping_settings_signature(config))
    if term_source == "concepts" and signature != st.session_state.get("term_mapping_signature"):
        _review_vocabulary(data, vocabulary, lexical_settings, config, signature)

    if st.button("Generate term map", type="primary", key="vos-generate"):
        appearance = st.session_state.get("term_mapping_appearance", {})
        st.session_state.pop("term_mapping_results", None)
        st.session_state.pop("term_mapping_signature", None)
        st.session_state.pop("term_mapping_preview", None)
        try:
            with st.spinner("Counting terms and generating the map…"):
                result = run_term_map(data, text_column=text_column, config={**config, **appearance},
                                      lexical_vocabulary=vocabulary if retained else None,
                                      lexical_settings=lexical_settings)
            _keep_preview(result)
            st.session_state.pop("concept_review_preview", None)
            st.session_state["term_mapping_results"] = result
            st.session_state["term_mapping_signature"] = signature
        except ValueError as exc:
            st.error(str(exc))
    result = st.session_state.get("term_mapping_results")
    if result is None:
        return
    if st.session_state.get("term_mapping_signature") != signature:
        st.info("Generate the map again to use the new settings.")
        return

    left, right = st.columns(2)
    left.metric("Mapped terms", len(result["tables"]["terms"]))
    right.metric("Network links", len(result["tables"]["links"]))
    for warning in result["warnings"]:
        st.caption(warning)
    st.subheader("Term co-occurrence map")
    settings = resolve_term_map_config(result["metadata"]["settings"])
    saved_appearance = st.session_state.get("term_mapping_appearance", {})
    if result.get("map_render_revision") != _MAP_RENDER_REVISION:
        saved_appearance = {"gradient_circles": DEFAULT_TERM_MAP_CONFIG["gradient_circles"], **saved_appearance}
    with st.expander("Map appearance", expanded=True):
        appearance = _appearance_controls({**settings, **saved_appearance})
    st.session_state["term_mapping_appearance"] = appearance
    exports_current = result.get("map_render_revision") == _MAP_RENDER_REVISION and all(
        settings[key] == value for key, value in appearance.items()
    )
    if exports_current:
        exports = result["exports"]
        if "term_map.svg" not in exports:
            with ZipFile(BytesIO(exports["chronotome_term_map_outputs.zip"])) as archive:
                exports["term_map.svg"] = archive.read("term_map.svg")
        svg = exports["term_map.svg"]
    else:
        preview_signature = (_MAP_RENDER_REVISION, *signature, tuple(appearance.items()))
        svg = _styled_preview(result, {**settings, **appearance}, preview_signature)
    map_key = sha256(repr(signature).encode()).hexdigest()[:20]
    term = render_interactive_map(svg, result["tables"]["terms"]["label"].tolist(), key=f"vos-map-{map_key}")
    if term:
        merges = preprocessing.get("tables", {}).get("term_variant_merges")
        using_cleaned_text = retained or (term_source == "raw_text" and text_column == "Processed_Text")
        phrases = {}
        for original, replacement in config["term_thesaurus"].items():
            if replacement:
                phrases.setdefault(replacement, []).append(original)
        if term_source in {*KEYWORD_FIELDS, "noun_phrases"}:
            st.caption("These examples show the original wording. A single paper can contain several examples.")
        render_term_context(
            thematic_context_data(preprocessing) if using_cleaned_text else data,
            term, key=f"vos-context-{map_key}", papers=data,
            term_merges=dict(zip(merges["Plural"], merges["Singular"])) if using_cleaned_text and merges is not None else None,
            surface_forms=preprocessing.get("term_surface_forms") if using_cleaned_text else None,
            phrase_aliases=preprocessing.get("term_phrase_aliases") if using_cleaned_text else phrases,
            exact_keyword=term_source in KEYWORD_FIELDS,
            use_processed=using_cleaned_text,
            source_fields=None if using_cleaned_text else result["metadata"]["source_fields"],
            concept_index=result.get("concept_index") if term_source == "concepts" else None,
        )
    svg_link, zip_link, excel_link = st.columns(3)
    svg_link.download_button("Download map (SVG)", svg, "term_map.svg", "image/svg+xml", key="vos-download-svg")
    zip_action = zip_link.empty()

    if not exports_current and zip_action.button("Prepare ZIP and Excel for this appearance", key="vos-prepare-downloads"):
        try:
            with st.spinner("Preparing the publication files…"):
                updated = restyle_term_map(result, appearance)
            _keep_preview(updated)
            st.session_state["term_mapping_results"] = result = updated
            st.session_state.pop("term_mapping_preview", None)
            exports_current = True
        except ValueError as exc:
            st.error(str(exc))
    if exports_current:
        zip_action.download_button(
            "Download map and results (ZIP)", result["exports"]["chronotome_term_map_outputs.zip"],
            "chronotome_term_map_outputs.zip", "application/zip", key="vos-download",
        )
        excel_link.download_button(
            "Download tables (Excel)", result["exports"]["term_map_tables.xlsx"],
            "term_map_tables.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="vos-xlsx",
        )
        _vosviewer_downloads(result["exports"])
    else:
        st.caption("Prepare the downloads above to include the new appearance in the VOSviewer files.")
    st.subheader("Map data")
    sections = {
        "terms": "Mapped terms", "links": "Links", "term_selection": "Term selection",
        "score_coverage": "Score coverage", "parameters": "Settings",
    }
    if "concept_review" in result["tables"]:
        sections["concept_review"] = "Vocabulary review"
    for key, tab in zip(sections, st.tabs(list(sections.values()))):
        with tab:
            table = result["tables"][key]
            if key == "concept_review":
                _show_concept_review(table, len(table))
                continue
            if key == "parameters" and not exports_current:
                table = table.copy()
                table["Value"] = [
                    json.dumps(appearance[parameter], ensure_ascii=False) if parameter in appearance else value
                    for parameter, value in table[["Parameter", "Value"]].itertuples(index=False, name=None)
                ]
            if len(table) > 2_000:
                st.caption(f"Showing 2,000 of {len(table):,} rows. The Excel and ZIP downloads include the full table.")
            st.dataframe(table.head(2_000), hide_index=True, width="stretch")
