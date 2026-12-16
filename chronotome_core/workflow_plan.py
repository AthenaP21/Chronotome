"""Output choices and computation dependencies for the batch workflow."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .advanced_analyses import ADVANCED_ANALYSES
from .batch_discovery import DISCOVERY_REPORTS, normalize_discovery_settings
from .institutional_bibliometrics import GLOBAL_INSTITUTIONAL_MODES
from .regions import COUNTRY_OPTIONS, REGION_PRESETS


REGIONAL_SCOPES = tuple(GLOBAL_INSTITUTIONAL_MODES.values())

# Standard run: preserve the historical selection; additional maps are opt-in.
WORKFLOW_DEFAULTS = {
    "run_corpus": True,
    "run_geographic": True,
    "advanced_analyses": tuple(ADVANCED_ANALYSES),
    "run_thematic_preprocessing": True,
    "run_topic_models": True,
    "run_advanced_thematic": True,
    "run_topic_institutional": True,
    "run_term_map": False,
    "institutional_networks": tuple(GLOBAL_INSTITUTIONAL_MODES),
    "run_communities": True,
    "regional_networks": (),
    "country_case_studies": (),
    "run_topic_agreement": False,
    "topic_cooccurrence_model": "LDA",
    "topic_cooccurrence_threshold": 0.1,
    "run_network_backbone": False,
    "backbone_method": "disparity",
    "backbone_alpha": 0.05,
    "backbone_top_n": 10,
    "run_time_machine": False,
    "time_machine_periods": None,
    "discovery_reports": (),
    "discovery_settings": None,
}


def normalize_workflow_config(config: Mapping) -> dict:
    """Validate before running anything; use catalog order for reproducible archives."""
    result = dict(config)
    for key, default in WORKFLOW_DEFAULTS.items():
        if isinstance(default, bool) and not isinstance(result[key], bool):
            raise ValueError(f"{key} must be true or false.")
    for key, catalog in (
        ("advanced_analyses", ADVANCED_ANALYSES),
        ("institutional_networks", GLOBAL_INSTITUTIONAL_MODES),
        ("discovery_reports", DISCOVERY_REPORTS),
        ("country_case_studies", ("Top country", *COUNTRY_OPTIONS)),
    ):
        values = result[key]
        if (isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
                or not all(isinstance(value, str) for value in values)):
            raise ValueError(f"{key} must be a sequence of option names.")
        selected = set(values)
        unknown = selected.difference(catalog)
        if unknown:
            raise ValueError(f"Unknown option(s) for {key}: " + ", ".join(sorted(unknown)))
        result[key] = tuple(value for value in catalog if value in selected)
    pairs = result["regional_networks"]
    if not isinstance(pairs, Sequence) or isinstance(pairs, (str, bytes)):
        raise ValueError("regional_networks must be a sequence of (region, publication scope) pairs.")
    chosen_pairs = set()
    for pair in pairs:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not all(isinstance(item, str) for item in pair)):
            raise ValueError("Each regional_networks entry must be a (region, publication scope) pair.")
        region, scope = pair
        if region not in REGION_PRESETS:
            raise ValueError(f"Unknown regional_networks region: {region}")
        if scope not in REGIONAL_SCOPES:
            raise ValueError(f"Unknown regional_networks publication scope: {scope}")
        chosen_pairs.add((region, scope))
    result["regional_networks"] = tuple(
        (region, scope) for region in REGION_PRESETS for scope in REGIONAL_SCOPES
        if (region, scope) in chosen_pairs
    )
    countries = result["country_case_studies"]
    if "Top country" in countries and len(countries) > 1:
        raise ValueError("Choose automatic country selection or specific countries, not both.")
    if result["topic_cooccurrence_model"] not in ("LDA", "NMF"):
        raise ValueError("Choose LDA or NMF for topic co-occurrence.")
    for key in ("topic_cooccurrence_threshold", "backbone_alpha"):
        if type(result[key]) not in (int, float) or not 0 < result[key] < 1:
            raise ValueError(f"{key} must be a number strictly between zero and one.")
    if result["backbone_method"] not in ("disparity", "strongest"):
        raise ValueError("Choose disparity or strongest for backbone_method.")
    if type(result["backbone_top_n"]) is not int or result["backbone_top_n"] < 1:
        raise ValueError("backbone_top_n must be a positive integer.")
    if (result["run_network_backbone"] or result["run_time_machine"]) and not (
        result["institutional_networks"] or result["regional_networks"]
    ):
        raise ValueError("Select a global or regional network for backbone or Time Machine reports.")
    if result["time_machine_periods"] is not None:
        from .lineages import normalize_periods

        periods = normalize_periods(result["time_machine_periods"])
        if len(periods) != 2:
            raise ValueError("Time Machine requires exactly two periods.")
        result["time_machine_periods"] = periods
    result["discovery_settings"] = normalize_discovery_settings(result["discovery_settings"])
    return result


@dataclass(frozen=True)
class WorkflowPlan:
    corpus: bool
    geographic: bool
    thematic: bool
    topics: bool


def uses_concepts(config: Mapping) -> bool:
    source = (config.get("term_map_config") or {}).get("term_source", "concepts")
    return (config["run_term_map"] and source == "concepts") or any(
        (config.get("discovery_settings") or {}).get(name, {}).get("entity") == "concepts"
        for name in config["discovery_reports"] if name in {"radar", "lineages"}
    )


def map_uses_thematic_input(config: Mapping) -> bool:
    source = (config.get("term_map_config") or {}).get("term_source", "concepts")
    return source in {"concepts", "lexical"} or (
        source == "raw_text" and config.get("term_map_text_field", "Processed_Text") == "Processed_Text"
    )


def workflow_plan(config: Mapping) -> WorkflowPlan:
    """Which stages must compute data, even if their own reports are unchecked?"""
    radar = (config["discovery_settings"] or {}).get("radar", {})
    topics = (
        config["run_topic_models"] or config["run_advanced_thematic"]
        or config["run_topic_institutional"] or config["run_topic_agreement"]
        or ("radar" in config["discovery_reports"] and radar.get("entity") in ("lda", "nmf"))
    )
    return WorkflowPlan(
        corpus=config["run_corpus"],
        geographic=config["run_geographic"] or bool(config["country_case_studies"]),
        thematic=config["run_thematic_preprocessing"] or topics or uses_concepts(config) or (
            config["run_term_map"] and map_uses_thematic_input(config)
        ),
        topics=topics,
    )
