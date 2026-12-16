"""Read the English Scopus plain-text export, not delimited or RIS text."""

from __future__ import annotations

import re
from collections.abc import Iterator
from urllib.parse import parse_qsl

# Match only Scopus labels. A reference can itself start with e.g. "W3C:".
_LABELS = {name.upper(): name for name in (
    "DOI", "Affiliations", "Authors with affiliations", "Abstract", "Author Keywords",
    "Index Keywords", "Molecular Sequence Numbers", "Chemicals/CAS", "Tradenames",
    "Manufacturers", "Funding Details", "Funding Texts", "References",
    "Correspondence Address", "Editors", "Publisher", "Sponsors", "Conference name",
    "Conference date", "Conference location", "Conference code", "ISSN", "ISBN",
    "CODEN", "PubMed ID", "Language of Original Document", "Abbreviated Source Title",
    "Document Type", "Publication Stage", "Open Access", "Source",
)}
# Some proceedings have no source title: "(2025), pp. 1 - 4, Cited 0 times."
_YEAR = re.compile(r"^\((\d{4})\)(?:\s+|(?=,))(.+)$")
_AUTHOR_IDS = re.compile(r"\d+(?:;\s*\d+)*;?")
_EID = r"2-s2\.0-[0-9]+"
_END = re.compile(rf"^[ \t]*EID:[ \t]*({_EID})[ \t]*\r?$", re.MULTILINE)
_INWARD = re.compile(r"https?://(?:www\.)?scopus\.com/inward/record\.uri\?([^\s#]+)", re.I)
_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
_CITED = re.compile(r",\s*Cited\s+(\d{1,3}(?:,\d{3})+|\d+)\s+times?\.?$", re.I)
_VOLUME = re.compile(
    r"(\d+[\w.-]*(?: [A-Z]+)?|[A-Z]-?\d+|Part F\d+[\w.-]*(?: \d{4})?)?\s*(?:\(([^()]+)\))?"
)


def _inward_eid(link: str) -> str | None:
    """Only trust an unambiguous work ID on a Scopus record URL. Never follow it."""
    match = _INWARD.fullmatch(link)
    if not match:
        return None
    fields = parse_qsl(match[1], keep_blank_values=True, max_num_fields=64)
    ids = [value for key, value in fields if key.casefold() == "eid"]
    if len(ids) != 1 or not re.fullmatch(_EID, ids[0]):
        raise ValueError("Missing or ambiguous EID in Scopus publication link.")
    return ids[0]


def _publication(row, source):
    """Peel labelled suffixes from the right: conference titles can contain commas."""
    cited = _CITED.search(source)
    if cited:
        row["Cited by"] = cited[1].replace(",", "")
        source = source[:cited.start()]
    elif re.search(r",\s*Cited\s", source, re.I):
        raise ValueError("Invalid Scopus citation count.")

    journal, separator, last = source.rpartition(",")
    pages = re.fullmatch(r"\s*pp?\.\s*([\w.]+)(?:\s*[-–]\s*([\w.]+))?", last)
    if separator and pages:
        row["Page start"] = pages[1]
        if pages[2]:
            row["Page end"] = pages[2]
        source = journal
    journal, separator, last = source.rpartition(",")
    article = re.fullmatch(r"\s*art\. no\.\s*(\S.*)", last, re.I)
    if separator and article:
        row["Art. No."] = article[1]
        source = journal
    journal, separator, last = source.rpartition(",")
    volume = _VOLUME.fullmatch(last.strip())
    if separator and volume and any(volume.groups()):
        if volume[1]:
            row["Volume"] = volume[1]
        if volume[2]:
            row["Issue"] = volume[2]
        source = journal
    elif separator and not journal and re.fullmatch(r"[IVXLCDM]+", last.strip()):
        row["Volume"] = last.strip()
        source = ""
    if source.strip():
        row["Source title"] = source.strip()


def _metadata(row, lines):
    parts = {}
    current = None
    for line in lines:
        if not line:
            continue
        label, sep, value = line.partition(":")
        field = _LABELS.get(label) if sep else None
        if sep and re.fullmatch(r"FUNDING TEXT(?: \d+)?", label):
            field = "Funding Texts"
        if label in ("EID", "AUTHOR FULL NAMES") or current == "Source":
            raise ValueError("Missing or invalid Scopus EID between records.")
        if line.startswith(("https://", "http://")) and current in (None, "DOI"):
            if "Link" in row:
                raise ValueError("Multiple publication links in a Scopus record.")
            row["Link"] = line
            current = None
        elif field and not (current == "References" and field == "DOI"):
            if field == "Source" and value.strip().casefold() != "scopus":
                raise ValueError("Conflicting database in Scopus text.")
            current = field
            parts.setdefault(field, []).append([value.strip()])
        elif current:
            parts[current][-1].append(line)
        else:
            raise ValueError("Unexpected line in Scopus record. Check the original export.")
    for name, entries in parts.items():
        row[name] = "; ".join(" ".join(lines) for lines in entries)


def _record(block, eid):
    lines = [line.strip() for line in block.strip().split("\n")]
    # The unlabelled title precedes the (year) line. Up to three author lines
    # (abbreviated names, full names, Scopus IDs) can come before the title.
    pos = next((i for i in range(1, min(len(lines), 5)) if _YEAR.match(lines[i])), None)
    if (pos is None or not lines[pos - 1] or lines[pos - 1].startswith("AUTHOR FULL NAMES:")
            or (pos > 1 and _AUTHOR_IDS.fullmatch(lines[pos - 1]) and not _AUTHOR_IDS.fullmatch(lines[pos - 2]))):
        raise ValueError(f"Missing Scopus title or (year) source line before {eid}.")
    row = {"EID": eid, "Title": lines[pos - 1]}
    authors = lines[:pos - 1]
    if authors and _AUTHOR_IDS.fullmatch(authors[-1]):
        row["Author(s) ID"] = authors.pop()
    if authors and authors[-1].startswith("AUTHOR FULL NAMES:"):
        row["Author full names"] = authors.pop().partition(":")[2].strip()
    if authors:
        if len(authors) != 1 or not authors[0] or authors[0].startswith("AUTHOR FULL NAMES:"):
            raise ValueError(f"Unexpected Scopus author or title lines before {eid}.")
        row["Authors"] = authors[0]
    row["Year"], source = _YEAR.match(lines[pos]).groups()
    _publication(row, source)
    _metadata(row, lines[pos + 1:])
    return row


def _paragraphs(body: str) -> Iterator[str]:
    """Yield blank-line-delimited blocks without copying a whole export into a list."""
    start = 0
    for boundary in _PARAGRAPH_BREAK.finditer(body):
        block = body[start:boundary.start()].strip()
        if block:
            yield block
        start = boundary.end()
    if last := body[start:].strip():
        yield last


def _linked_records(body: str) -> Iterator[dict[str, str]]:
    """Inward-link exports pair a citation paragraph with a labelled metadata paragraph."""
    blocks = _paragraphs(body)
    for header in blocks:
        link = header.rpartition("\n")[2].strip()
        eid = _inward_eid(link)
        if not eid:
            raise ValueError("Expected a Scopus publication link with an EID after the title and year.")
        row = _record(header, eid)
        metadata = next(blocks, None)
        if row.get("Link") != link or not metadata:
            raise ValueError(f"Incomplete Scopus record for {eid}. Check the publication link and metadata.")
        _metadata(row, (line.strip() for line in metadata.split("\n")))
        yield row


def read_scopus_text(body: str) -> Iterator[dict[str, str]]:
    """Read a single native layout after the English Scopus export header."""
    if not body or body.isspace():
        raise ValueError("No Scopus publication records found.")
    if not _END.search(body):
        yield from _linked_records(body)
        return
    start = 0
    for end in _END.finditer(body):
        row = _record(body[start:end.start()], end[1])
        linked_id = _inward_eid(row.get("Link", ""))
        if linked_id and linked_id != row["EID"]:
            raise ValueError("Conflicting Scopus EIDs in the publication link and record footer.")
        yield row
        start = end.end()
    if body[start:].strip():
        raise ValueError("Missing or incomplete Scopus record. Export plain text including the EID for each publication.")
