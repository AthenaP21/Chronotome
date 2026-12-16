"""Identify export profiles independently of file names and suggest column mappings."""

from __future__ import annotations

import re
import unicodedata
from difflib import get_close_matches

import pandas as pd

from .preprocessing import FINAL_COLUMNS, SCOPUS_MAP, WOS_MAP


def _key(label: str) -> str:
    """Compare tabular labels across capitalization, underscores and punctuation."""
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", label).casefold()))


MAPPING_FIELDS = tuple(name for name in FINAL_COLUMNS if name not in {
    "Primary Database", "Databases", "Source Files",
})
_FIELDS = {name: name for name in MAPPING_FIELDS}
_PUBMED = {
    "TI": "Title", "AU": "Authors", "FAU": "Author Full Names", "CN": "Authors",
    "JT": "Source Title", "BTI": "Source Title", "TA": "Journal Abbreviation",
    "DP": "Publication Year", "VI": "Volume", "IP": "Issue", "AB": "Abstract",
    "PT": "Document Type", "LA": "Language", "IS": "ISSN", "PB": "Publisher",
    "AD": "Affiliations", "GR": "Funding Orgs", "OT": "Author Keywords",
    "RF": "Cited Reference Count", "CR": "Cited References Raw",
    "first_page": "Start Page", "last_page": "End Page",
    "Journal/Book": "Source Title",
}
_DIMENSIONS = {
    "PubYear": "Publication Year", "Source title/Anthology title": "Source Title",
    "Times cited": "Cited by", "Authors (Raw Affiliation)": "Affiliations",
    "Authors Affiliations": "Affiliations",
    "Authors Affiliations - Name of Research organization": "Affiliations",
    "Research Organizations - standardized": "Affiliations",
    "Funder": "Funding Orgs", "Funding": "Funding Text",
    "Cited references": "Cited References Raw", "Publication Type": "Document Type",
}
_OPENALEX = {
    "display_name": "Title", "type": "Document Type", "cited_by_count": "Cited by",
    "raw_affiliation_strings": "Affiliations", "funders": "Funding Orgs",
    "primary_location.source.display_name": "Source Title",
    "primary_location.source.issn": "ISSN", "ids.isbn": "ISBN",
    "first_page": "Start Page", "last_page": "End Page",
    "biblio.first_page": "Start Page", "biblio.last_page": "End Page",
    "biblio.volume": "Volume", "biblio.issue": "Issue",
}
_RIS = {
    "TY": "Document Type", "TI": "Title", "T1": "Title", "AU": "Authors",
    "A1": "Authors", "PY": "Publication Year", "Y1": "Publication Year", "DO": "DOI",
    "JF": "Source Title", "JO": "Source Title", "T2": "Source Title",
    "JA": "Journal Abbreviation", "J2": "Journal Abbreviation", "AB": "Abstract",
    "N2": "Abstract", "VL": "Volume", "IS": "Issue", "SP": "Start Page",
    "EP": "End Page", "AD": "Affiliations", "LA": "Language", "PB": "Publisher",
}
_BIBTEX = {
    "entry_type": "Document Type", "author": "Authors", "year": "Publication Year",
    "journal": "Source Title", "booktitle": "Source Title", "shortjournal": "Journal Abbreviation",
    "number": "Issue", "affiliation": "Affiliations",
    "first_page": "Start Page", "last_page": "End Page",
}
_CUSTOM = {
    "paper name": "Title", "article title": "Title", "paper title": "Title",
    "publication title": "Title", "document title": "Title", "work title": "Title",
    "researchers": "Authors", "author": "Authors", "author names": "Authors",
    "year": "Publication Year", "publication date": "Publication Year",
    "journal": "Source Title", "journal name": "Source Title",
    "organization": "Affiliations", "institution": "Affiliations",
    "affiliation": "Affiliations", "addresses": "Affiliations",
    "citation total": "Cited by", "citation count": "Cited by", "times cited": "Cited by",
    "digital identifier": "DOI", "digital object identifier": "DOI",
    "summary": "Abstract", "references": "Cited References Raw",
    "cited references": "Cited References Raw", "reference count": "Cited Reference Count",
}


def _custom_suggestions(frame: pd.DataFrame, mapping: dict[str, str]) -> None:
    """Suggest, never certify, uncertain mappings for review. Avoid guessing from IDs."""
    names = {_key(k): v for k, v in {**_FIELDS, **_CUSTOM}.items() if len(k) >= 7}
    for column in frame.columns:
        key = _key(column)
        if column in mapping or "id" in key.split() or "identifier" in key.split():
            continue
        target = None
        if 7 <= len(key) <= 64:
            similar = get_close_matches(key, names, n=1, cutoff=.93)
            if similar:
                target = names[similar[0]]
        if not target:
            # Only inspect a small sample. Do not copy entire text columns.
            sample = [str(x).strip() for x in frame[column].head(20).dropna() if str(x).strip()]
            if sample and all(re.fullmatch(
                    r"(?i)(?:doi:\s*|https?://(?:dx\.)?doi\.org/)?10\.\d{4,9}/\S+", x
            ) for x in sample):
                target = "DOI"
            elif len(sample) >= 2 and all(re.fullmatch(
                    r"(?:1[5-9]|20)\d{2}(?:[-/]\d{1,2}[-/]\d{1,2})?", x
            ) for x in sample):
                target = "Publication Year"
        if target and target not in mapping.values():
            mapping[column] = target


def suggest_mapping(frame: pd.DataFrame, format_name: str, database: str) -> dict[str, str]:
    """Return original → canonical fields. Physical syntax takes precedence for short tags."""
    if format_name == "RIS":
        aliases = dict(_RIS)
    elif format_name == "BibTeX":
        aliases = dict(_BIBTEX)
    elif format_name in {"MEDLINE", "PubMed XML"} or database == "PubMed":
        aliases = _PUBMED
    elif format_name == "Tagged text" or database == "WoS":
        aliases = dict(WOS_MAP)
        if database != "WoS":
            # OpenAlex's WoS-style output does not certify WoS classifications
            # or author-supplied keywords.
            for tag in ("DE", "ID", "WC", "WE", "SC"):
                aliases.pop(tag, None)
        if "Times Cited, WoS Core" not in frame:
            aliases["Times Cited, All Databases"] = "Cited by"
    else:
        aliases = {
            "Scopus": SCOPUS_MAP, "Dimensions": _DIMENSIONS, "OpenAlex": _OPENALEX,
        }.get(database, _CUSTOM)

    if format_name in {"RIS", "BibTeX"}:
        # A generic KW or keywords field alone does not establish author ownership.
        if database == "Scopus":
            aliases.update({"cited by": "Cited by", "Index Keywords": "Scopus Indexed Keywords",
                            "author_keywords": "Author Keywords", "affiliations": "Affiliations"})
            if "Document Type" in frame:
                # The provider's subtype is more specific than the generic container type.
                aliases.pop("entry_type" if format_name == "BibTeX" else "TY")
            if format_name == "RIS":
                aliases["C7"] = "Article Number"
            else:
                aliases["abbrev_source_title"] = "Journal Abbreviation"
                if frame.attrs.get("preamble") == "Scopus" or "author_keywords" in frame:
                    aliases["keywords"] = "Scopus Indexed Keywords"
        elif database == "WoS":
            aliases.update({"TC": "Cited by", "CR": "Cited References Raw"})
    by_label = {_key(column): column for column in frame.columns}
    mapping = {}
    fields = {**aliases, **_FIELDS} if database in {"WoS", "Scopus"} else {**_FIELDS, **aliases}
    for label, target in fields.items():
        # Preserve case-sensitive tags: a generic "id" is not WoS Keywords Plus.
        original = label if label in frame else None
        if original is None and len(label) > 2:
            original = by_label.get(_key(label))
        if original is not None and target in _FIELDS:
            mapping[original] = target
    if aliases is _CUSTOM:
        _custom_suggestions(frame, mapping)
    return mapping


# Only inspect fields describing the source or the *current* record. In
# particular, a DOI, a PMID or a citation to another database is not evidence.
_DATABASE_NAMES = {
    "web of science": "WoS", "web of science core collection": "WoS", "wos": "WoS",
    "scopus": "Scopus", "pubmed": "PubMed", "dimensions": "Dimensions", "openalex": "OpenAlex",
}
_ID_PATTERNS = {
    "Scopus": re.compile(r"2-s2\.0-\d+", re.I),
    "WoS": re.compile(r"WOS:[a-z0-9._-]+", re.I),
    "Dimensions": re.compile(r"(?:https?://(?:app\.)?dimensions\.ai/details/publication/)?pub\.\d+/?", re.I),
    "OpenAlex": re.compile(r"(?:https?://(?:api\.)?openalex\.org/(?:works/)?|openalex:\s*)?W\d+/?", re.I),
}
_ID_COLUMNS = {
    "eid", "scopus eid", "ut", "ut unique wos id", "accession number", "ut wos id", "an", "id",
    "publication id", "openalex id", "openalex work id", "dimensions url",
    "dimensions id", "ur", "url", "citation key",
}


def identifiers_by_row(frame: pd.DataFrame, format_name: str):
    """Yield provider, source field and normalized ID for the paper, not its references."""
    for column in frame:
        label = _key(column)
        if label not in _ID_COLUMNS or (column == "ID" and (format_name == "Tagged text" or "TI" in frame)):
            continue
        for position, value in enumerate(frame[column], 1):
            text = str(value).strip().casefold()
            for source, pattern in _ID_PATTERNS.items():
                # Ordinary BibTeX citation keys such as W2021 are user assigned.
                if label == "citation key" and source != "WoS":
                    continue
                if pattern.fullmatch(text):
                    key = text.rstrip("/").split("/")[-1].removeprefix("openalex:").strip()
                    yield position, source, column, key
                    break


def record_identifiers(frame: pd.DataFrame, format_name: str):
    for _, source, column, key in identifiers_by_row(frame, format_name):
        yield source, column, key


def _record_evidence(frame: pd.DataFrame, format_name: str) -> dict[str, list[str]]:
    """Scan all rows in identity columns, including conflicting IDs late in the file."""
    evidence: dict[str, list[str]] = {}
    if frame.attrs.get("preamble") == "Scopus":
        evidence["Scopus"] = ["Scopus export header."]
    if re.match(r'^"?Data source:\s*Dimensions\b', frame.attrs.get("preamble", ""), re.I):
        evidence["Dimensions"] = ["Dimensions export header."]
    for source, column in sorted({(db, col) for db, col, _ in record_identifiers(frame, format_name)}):
        evidence.setdefault(source, []).append(f"{source} record identifier in {column}.")
    for column in frame.columns:
        if _key(column) not in {"db", "database", "data source", "source", "database name"}:
            continue
        found = {_DATABASE_NAMES.get(str(value).strip().casefold()) for value in frame[column]}
        for source in sorted(found - {None}):
            evidence.setdefault(source, []).append(f"{source} source label in {column}.")
    return evidence


def detect_profile(frame: pd.DataFrame, format_name: str) -> dict:
    """Conservative source identification, independent from extension and upload order."""
    strong = _record_evidence(frame, format_name)
    likely: dict[str, list[str]] = {}
    labels = {_key(c) for c in frame.columns}
    if format_name in {"MEDLINE", "PubMed XML"} and "pmid" in labels:
        strong.setdefault("PubMed", []).append(f"{format_name} records with PMID.")
    elif format_name == "Tagged text":
        # An OpenAlex export can deliberately use this same syntax.
        if not strong and {"TI", "PT"}.issubset(frame.columns):
            likely["WoS"] = ["WoS-style tags, without a provider-specific accession number."]
    elif format_name not in {"RIS", "BibTeX"}:
        if {"authorships", "primary location", "referenced works"} <= labels:
            strong.setdefault("OpenAlex", []).append("OpenAlex work and authorship fields.")
        elif "cited by count" in labels and labels & {"authorships", "display name", "primary location"}:
            likely["OpenAlex"] = ["OpenAlex work fields."]
        if {"pmid", "journal book"} <= labels and labels & {"pmcid", "nihms id", "citation"}:
            strong.setdefault("PubMed", []).append("PubMed CSV journal and identifier fields.")
        if "publication id" in labels:
            markers = labels & {"pubyear", "dimensions url", "fcr", "rcr", "grid ids", "cited references"}
            if markers:
                pool = strong if len(markers) >= 2 else likely
                pool.setdefault("Dimensions", []).append("Dimensions publication and export fields.")
        if labels & {"times cited wos core", "wos categories", "web of science index"}:
            strong.setdefault("WoS", []).append("Web of Science indexing or citation fields.")
        elif {"article title", "publication year"} <= labels or {"TI", "PY"}.issubset(frame.columns):
            likely["WoS"] = ["Title and year fields use Web of Science labels."]
        if "title" in labels:
            markers = labels & {"eid", "cited by", "index keywords", "art no", "authors with affiliations"}
            if len(markers) >= 2:
                strong.setdefault("Scopus", []).append("Scopus citation and bibliographic fields.")
            elif markers or ("year" in labels and labels & {"author full names", "source title", "affiliations"}):
                likely["Scopus"] = ["Title with Scopus-style bibliographic fields."]

    candidates = strong or likely
    evidence = [reason for reasons in candidates.values() for reason in reasons]
    if len(candidates) > 1:
        database, status = "Unknown", "Ambiguous"
        evidence.append("Conflicting database signatures. Review the source before importing.")
    elif candidates:
        database = next(iter(candidates))
        status = "Confirmed" if strong else "Probable"
    else:
        database, status = "Unknown", "Generic"
        evidence.append("No distinctive source identifier or database-specific combination of fields.")

    profile = format_name
    if database == "Dimensions" and format_name in {"CSV", "TSV", "XLS", "XLSX"}:
        profile = "Bibliometric mapping" if "cited references" in labels else "Full record"
    elif format_name == "Tagged text":
        profile = "WoS-style tagged text"
    elif format_name in {"CSV", "TSV", "XLS", "XLSX"}:
        profile = "Tabular export" if database != "Unknown" else "Custom table"

    return {
        "database": database, "status": status, "profile": profile, "evidence": evidence,
        "mapping": suggest_mapping(frame, format_name, database),
    }
