"""One assessment of available evidence for the guided and batch workflows."""

from functools import lru_cache

import pandas as pd

from .entity_resolution import clean_affiliations, extract_country, unify_country_alias
from .preprocessing import select_author_text


def dataset_readiness(data, linked_tables=None):
    """Count papers with relevant evidence, not the number of source rows.

    Before entity resolution the network rows describe available inputs. After
    resolution, only accepted institutions and recognized countries count.
    """
    def present(field):
        if field not in data:
            return pd.Series(False, index=data.index)
        return data[field].astype("string").str.strip().ne("").fillna(False)

    def linked(name):
        table = (linked_tables or {}).get(name)
        if table is None or table.empty or "Chronotome_ID" not in data:
            return pd.Series(False, index=data.index)
        return data["Chronotome_ID"].isin(table["Chronotome_ID"].unique())

    @lru_cache(maxsize=4096)
    def recognized(suffix):
        return bool(unify_country_alias(suffix, None))

    def has_country(value):
        return any(recognized(extract_country(entry)) for entry in
                   (clean_affiliations(value) or "").split(";") if entry)

    institutions = present("Affiliations")
    if "Institutions_Network_Eligible" in data:
        institutions = data["Institutions_Network_Eligible"].str.len().gt(0)
    if "Country_Count" in data:
        countries = data["Country_Count"].gt(0).fillna(False)
    else:
        countries = data["Affiliations"].map(has_country) if "Affiliations" in data else institutions
    text = (present("Title") | present("Abstract") | present("Author Keywords") |
            present("Keywords Plus") | present("Scopus Indexed Keywords") |
            linked("keywords") | linked("classifications"))
    authors = select_author_text(data).astype("string").str.strip().ne("").fillna(False)
    citations = pd.to_numeric(data.get("Cited by", pd.Series(index=data.index, dtype=float)),
                              errors="coerce").notna()
    sources = present("Source Title")
    years = present("Publication Year")
    rows = {
        "Publication trends": years,
        "Author productivity": authors,
        "Source productivity": sources,
        "Citation counts": citations,
        "Year-normalized citation inputs": citations & years,
        "Author citation inputs": authors & citations,
        "Source citation inputs": sources & citations,
        "Institutional analysis": institutions,
        "Geographic analysis": countries,
        "Regional analysis": institutions & countries,
        "Thematic text": text,
        "Abstract-based thematic analysis": present("Abstract"),
        "Bibliographic coupling": present("Cited References Raw") | linked("references"),
        "Funding analysis": present("Funding Orgs") | present("Funding Text") | linked("funding"),
    }
    return pd.DataFrame([{
        "Analysis": name, "Usable papers": int(mask.sum()), "Total papers": len(data),
        "Coverage (%)": round(100 * int(mask.sum()) / len(data), 2) if len(data) else 0,
        "Status": "Available" if len(data) and mask.all() else "Partial coverage" if mask.any() else "Unavailable",
    } for name, mask in rows.items()])


# Multi-output reports remain available if only some of their panels lack data.
_REQUIREMENTS = {
    "Geographic analysis": "Geographic analysis",
    "Institutional analysis": "Institutional analysis",
    "Regional analysis": "Regional analysis",
    "Thematic analysis": "Thematic text",
    "VOS term mapping": "Thematic text",
    "run_geographic": "Geographic analysis",
    "run_topic_institutional": "Institutional analysis",
    "run_thematic_preprocessing": "Thematic text",
    "run_advanced_thematic": "Thematic text",
    "run_topic_models": "Thematic text",
    "run_term_map": "Thematic text",
    "advanced-articles": "Citation counts",
    "advanced-authors": "Author citation inputs",
    "advanced-hot": "Year-normalized citation inputs",
    "advanced-team": "Author citation inputs",
    "advanced-landscape": "Source citation inputs",
    "advanced-bradford": "Source productivity",
}


def limitations(report):
    """Return disabled choices with their explanations; missing assessments are not failures."""
    if report is None or report.empty:
        return {}
    missing = set(report.loc[report["Usable papers"] == 0, "Analysis"])
    messages = {
        "Institutional analysis": "No usable institutional affiliations.",
        "Geographic analysis": "No recognized affiliation countries.",
        "Regional analysis": "No papers with both institutions and affiliation countries.",
        "Thematic text": "No titles, abstracts or vocabulary terms.",
        "Citation counts": "No observed citation counts.",
        "Year-normalized citation inputs": "No papers with both a year and a citation count.",
        "Author citation inputs": "No papers with both authors and a citation count.",
        "Source citation inputs": "No papers with both a source and a citation count.",
        "Source productivity": "No publication source titles.",
    }
    disabled = {key: messages[field] for key, field in _REQUIREMENTS.items() if field in missing}
    if "Thematic text" in missing:
        disabled["run_topic_institutional"] = messages["Thematic text"]
    return disabled
