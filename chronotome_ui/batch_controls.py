"""Additional report settings for a single Full workflow run."""

from dataclasses import dataclass
from datetime import date

import streamlit as st

from chronotome_core import DEFAULT_CONFIG
from chronotome_core.batch_discovery import DISCOVERY_REPORTS
from chronotome_core.database_sensitivity import TERM_FIELDS
from chronotome_core.discovery_terms import ENTITY_FIELDS, VOCABULARY_ENTITIES
from chronotome_core.diversity import CLASSIFICATION_SYSTEMS, classification_systems
from chronotome_core.lineages import SIMILARITIES, normalize_periods
from chronotome_core.network_periods import publication_year
from chronotome_core.vocabulary import available_vocabulary_sources
from chronotome_ui.discovery_controls import ENTITY_LABELS, concept_length, lineage_matching, parse_periods


@dataclass(frozen=True)
class BatchProfile:
    years: tuple[int, ...]
    sources: int
    systems: tuple[str, ...] | None
    keywords: bool
    authors: bool


def batch_profile(data, linked=None):
    """Keep only small selection hints, never source rows, in the import review cache."""
    years = {y for raw in data.get("Publication Year", ()) if (y := publication_year(raw))}
    sources = {db for values in data.get("Databases", ()) if isinstance(values, (tuple, list)) for db in values}
    # Linked classifications are assembled during ingestion, not during raw-file review.
    systems = tuple(classification_systems(data, linked)) if linked is not None else None
    keywords = bool(set(available_vocabulary_sources(data)).intersection(ENTITY_FIELDS["keywords"]))
    authors = any(
        isinstance(value, str) and value.strip()
        for field in ENTITY_FIELDS["authors"] for value in data.get(field, ())
    )
    return BatchProfile(tuple(sorted(years)), len(sources), systems, keywords, authors)


def extra_limitations(profile, blocked):
    """Only rule out reports whose inputs are known to be unavailable."""
    reasons = {name: blocked[depends] for name, depends in (
        ("cases", "run_geographic"),
        ("run_topic_agreement", "run_topic_models"),
        ("discovery-partnerships", "Institutional analysis"),
        ("discovery-lineages", "Thematic analysis"),
    ) if depends in blocked}
    if profile:
        if not profile.years:
            reasons["cases"] = "Country profiles require publication years."
        if len(profile.years) < 2:
            for name in ("run_time_machine", "discovery-radar", "discovery-lineages"):
                reasons[name] = "This report needs papers from at least two publication years."
        if profile.sources < 2:
            reasons["discovery-database_sensitivity"] = "Include at least two databases in the same collection."
        if profile.systems == ():
            reasons["discovery-diversity"] = "No subject classifications were found in this collection."
    return reasons


def _periods_input(label, key, automatic, *, pair=False):
    raw = st.text_input(label, key=key, placeholder=automatic,
                        help="Use inclusive years in order, e.g. 2000–2009, 2010–2019. Leave blank for automatic periods.")
    if not raw.strip():
        return None
    periods = parse_periods(raw)
    if pair and len(periods) != 2:
        raise ValueError("Time Machine requires exactly two periods, e.g. 2010–2014, 2015–2019.")
    return normalize_periods(periods)


def _network_options(selection):
    if selection["run_network_backbone"]:
        labels = {"disparity": "Locally important links (disparity filter)", "strongest": "Most shared papers"}
        left, right = st.columns(2)
        method = left.selectbox("Network backbone", tuple(labels), format_func=labels.__getitem__,
                                key="full-backbone-method")
        selection["backbone_method"] = method
        if method == "disparity":
            selection["backbone_alpha"] = right.selectbox(
                "Significance threshold", (.001, .01, .05, .1, .2), index=2, key="full-backbone-alpha",
            )
        else:
            selection["backbone_top_n"] = right.number_input(
                "Strongest links per map", 1, value=DEFAULT_CONFIG["backbone_top_n"], key="full-backbone-count",
            )
    if selection["run_time_machine"]:
        selection["time_machine_periods"] = _periods_input(
            "Time Machine: two periods", "full-time-periods",
            "Automatic: split each network’s publication years in half", pair=True,
        )


def _partners(profile):
    focus = st.text_input(
        "Institution to compare", key="full-partner-name", placeholder="Automatic: most published eligible institution",
        help="Use the exact name from Entity resolution, or leave this blank.",
    )
    left, middle, right = st.columns(3)
    options = {
        "institution": focus.strip() or None,
        "min_papers": left.number_input("Minimum papers per candidate", 1, 1000, 2, key="full-partner-min"),
        "top_k": middle.number_input("Maximum suggestions", 1, 100, 10, key="full-partner-count"),
    }
    if profile and len(profile.years) > 1:
        options["cutoff_year"] = right.selectbox(
            "Historical backtest cutoff", profile.years[:-1], index=None, placeholder="No backtest",
            key="full-partner-cutoff", help="Rank partners using papers through this year, then check later joint papers.",
        )
    return options


def _databases():
    left, right = st.columns(2)
    return {
        "term_source": left.selectbox("Terms to compare", tuple(TERM_FIELDS), key="full-database-terms"),
        "top_n": right.number_input("Entries per ranking", 1, 100, 10, key="full-database-count"),
    }


def _longitudinal(report, profile, blocked):
    radar = report == "radar"
    choices = list(ENTITY_FIELDS if radar else VOCABULARY_ENTITIES)
    if profile and not profile.keywords:
        choices.remove("keywords")
    if radar and profile and not profile.authors:
        choices.remove("authors")
    for entity, prerequisite in (("terms", "Thematic analysis"), ("concepts", "Thematic analysis"),
                                 ("lda", "run_topic_models"),
                                 ("nmf", "run_topic_models"), ("institutions", "Institutional analysis"),
                                 ("countries", "Geographic analysis"), ("journals", "advanced-bradford")):
        if entity in choices and prerequisite in blocked:
            choices.remove(entity)
    if not choices:
        raise ValueError(f"No usable inputs for {DISCOVERY_REPORTS[report]}. Deselect the report or change the dataset.")
    prefix = "full-" + report
    left, middle, right = st.columns(3)
    entity = left.selectbox("Track", choices, format_func=ENTITY_LABELS.__getitem__, key=prefix + "-entity")
    settings = {
        "entity": entity,
        "min_documents": middle.number_input("Minimum papers" if radar else "Minimum papers per period",
                                              1, value=3 if radar else 2, key=prefix + "-min"),
    }
    if entity == "concepts":
        settings["ngram"] = concept_length(right, prefix)
    elif entity == "terms":
        settings["ngram"] = right.selectbox("Words per term", (1, 2, 3, 4), key=prefix + "-ngram")
    elif entity in {"lda", "nmf"}:
        st.caption("The radar tracks each paper’s main topic. Chronotome fits both topic models automatically.")
    if radar:
        left, right = st.columns(2)
        settings["max_entities"] = left.number_input("Maximum entries to test", 1, 5000, 2000, key="full-radar-limit")
        if profile:
            years = profile.years
            incomplete = right.multiselect("Incomplete years", years, default=[y for y in years if y >= date.today().year],
                                           key="full-radar-years")
            settings["incomplete_years"] = tuple(incomplete)
            if incomplete:
                settings["include_incomplete"] = st.checkbox("Include incomplete years in burst detection",
                                                             key="full-radar-include")
                if not settings["include_incomplete"] and len(years) - len(incomplete) < 2:
                    raise ValueError("Burst detection requires at least two years. Include incomplete years or adjust the selection.")
        with st.popover("Burst detection settings"):
            settings["s"] = st.number_input("Burst multiplier", 1.05, 10., 2., step=.05, key="full-radar-multiplier")
            settings["gamma"] = st.number_input("Transition penalty", .05, 10., 1., step=.05, key="full-radar-penalty")
    else:
        left, right = st.columns(2)
        settings["similarity"] = left.selectbox("Similarity", tuple(SIMILARITIES),
                                                format_func=SIMILARITIES.__getitem__, key="full-lineage-metric")
        settings["max_terms"] = right.number_input("Maximum terms per period", 2, 250, 100, key="full-lineage-count")
        settings["periods"] = _periods_input("Lineages: 2–12 periods", "full-lineage-periods",
                                             "Automatic: divide the publication years into two or three periods")
        settings.update(lineage_matching("full-lineage"))
    return settings


def _diversity(profile, blocked):
    systems = profile.systems if profile and profile.systems is not None else CLASSIFICATION_SYSTEMS
    system = st.selectbox("Classification system", systems, index=None, placeholder="Automatic: first available system",
                          key="full-diversity-system", help="Each report uses one classification system.")
    institutions = "Institutional analysis" not in blocked
    participation = st.checkbox("Include institutional participation across communities", value=institutions,
                                disabled=not institutions, key="full-diversity-participation")
    return {"system": system, "participation": institutions and participation}


def extra_settings(selection, profile, blocked):
    """Build only settings for selected reports so hidden controls cannot trigger computations."""
    if selection["run_advanced_thematic"]:
        with st.expander("Topic co-occurrence"):
            left, right = st.columns(2)
            model = left.radio("Topic model", ("LDA", "NMF"), horizontal=True, key="full-topic-model")
            selection["topic_cooccurrence_model"] = model
            selection["topic_cooccurrence_threshold"] = right.slider(
                "Minimum LDA topic probability" if model == "LDA" else "Minimum relative NMF weight",
                .01, .50, DEFAULT_CONFIG["topic_cooccurrence_threshold"], .01, key=f"full-topic-threshold-{model}",
            )
            st.caption("Both weights must exceed the threshold. Citation impact and country specialization use LDA.")
    valid = True
    if selection["run_network_backbone"] or selection["run_time_machine"]:
        with st.expander("Network view settings", expanded=True):
            try:
                _network_options(selection)
            except ValueError as exc:
                st.warning(str(exc))
                valid = False
    if selection["discovery_reports"]:
        settings = {}
        with st.expander("Research discovery settings", expanded=True):
            for name in selection["discovery_reports"]:
                st.markdown(f"**{DISCOVERY_REPORTS[name]}**")
                if name == "partnerships":
                    settings[name] = _partners(profile)
                elif name == "database_sensitivity":
                    settings[name] = _databases()
                elif name == "diversity":
                    settings[name] = _diversity(profile, blocked)
                else:
                    try:
                        settings[name] = _longitudinal(name, profile, blocked)
                    except ValueError as exc:
                        st.warning(str(exc))
                        valid = False
        selection["discovery_settings"] = settings
    return valid
