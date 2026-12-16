"""Interpret provider-specific fields in identified Scopus RIS and BibTeX exports."""

from __future__ import annotations

import re
from itertools import chain, pairwise

import pandas as pd


# Repeated RIS notes and the single BibTeX note use semicolons. Some of those
# semicolons are part of a field (e.g. a list of funders), not field boundaries.
_NOTE = re.compile(
    r"(?:^|;)\s*(?:(EID|Export date|Cited by|Funding details|Funding text(?: \d+)?|"
    r"Correspondence address|Conference (?:name|date|location|sponsors|code))\s*:\s*|"
    r"(?:All|Gold|Green|Hybrid Gold|Bronze) Open Access(?=;|$))", re.I
)
_FIELDS = {
    "eid": "EID", "export date": "Export date", "cited by": "Cited by",
    "conference name": "Conference Title", "conference date": "Conference Date",
    "conference location": "Conference Location", "funding details": "Funding Orgs",
}
_PUBLICATION_URL = re.compile(
    r"https?://(?:www\.)?scopus\.com/pages/publications/([0-9]+)/?(?:[?#].*)?", re.I
)


def _annotations(note: str) -> dict[str, str]:
    """Recover labelled values while leaving free text in the original notes."""
    fields = {}
    funding = []
    for marker, following in pairwise(chain(_NOTE.finditer(note), (None,))):
        label = (marker[1] or "").lower()
        end = following.start() if following else len(note)
        value = note[marker.end():end].strip().rstrip(";").strip()
        if not value:
            continue
        if label == "cited by":
            if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", value):
                continue
            value = value.replace(",", "")
        if label == "eid" and not re.fullmatch(r"2-s2\.0-[0-9]+", value, re.I):
            continue
        if label.startswith("funding text"):
            funding.append(value)
        elif label in _FIELDS:
            fields.setdefault(_FIELDS[label], value)
    if funding:
        fields["Funding Text"] = "; ".join(funding)
    return fields


def enrich_scopus_records(frame: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Add Scopus metadata without discarding the native tags or guessing KW ownership."""
    note, url, subtype, fallback = {
        "RIS": ("N1", "UR", "M3", "TY"),
        "BibTeX": ("note", "url", "type", "entry_type"),
    }[kind]
    fields = frame.reindex(columns=[note, url, subtype, fallback]).fillna("")

    def additions():
        for notes, link, specific, generic in fields.itertuples(index=False, name=None):
            data = _annotations(notes)
            if "EID" not in data and (match := _PUBLICATION_URL.fullmatch(link)):
                data["EID"] = "2-s2.0-" + match[1]
            if specific or generic:
                data["Document Type"] = specific or generic
            yield data

    derived = pd.DataFrame.from_records(additions(), index=frame.index)
    # Explicit native fields take priority over information from notes and URLs.
    existing = {str(name).casefold().replace("_", " "): name for name in frame}
    for key in derived:
        column = existing.get(key.casefold(), key)
        if column in frame:
            frame[column] = frame[column].fillna(derived[key])
        else:
            frame[column] = derived[key]
    return frame
