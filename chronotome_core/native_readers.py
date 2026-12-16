"""Content-only readers for tagged and structured publication exports.

The keys returned here describe the *format*, not a claim about the database.
In particular, RIS and BibTeX retain accession numbers and database labels.

PubMed's article_ids, publication_types, keyword_details, grant_details and
correction_details are JSON arrays alongside the human-readable tags. XML adds
author_details (ordered authors, each with its own affiliations) and
reference_details (ordered citation lines and their own identifiers).
Identifier arrays carry the literal source and value; positions start at 1.
Flat address or identifier lists are never assigned to authors by position.
"""

from __future__ import annotations

import io
import json
import math
import re
from xml.etree.ElementTree import ParseError

import pandas as pd
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException


def _joined(values):
    return "; ".join(str(value).strip() for value in values if value and str(value).strip()) or None


def _year(date):
    match = re.search(r"\b(\d{4})(?:\d{4})?\b", date or "")
    return match[1] if match else None


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _pages(record, raw):
    """Derive pages only for complete numeric ranges, not locators or abbreviated ranges."""
    match = re.fullmatch(r"(\d{1,8})\s*(?:--?|[–—])\s*(\d{1,8})", raw or "")
    if match and int(match[1]) <= int(match[2]):
        record.setdefault("first_page", match[1])
        record.setdefault("last_page", match[2])


def _serial_identifiers(record, serials):
    """RIS SN can contain ISSNs, ISBNs or arbitrary strings. Retain the original in every case."""
    identifiers = {"ISSN": [], "ISBN": []}
    for serial in serials:
        for part in serial.split(";"):
            part = re.sub(r"\s*\((?:print|electronic|online)\)\s*$", "", part, flags=re.I)
            match = re.fullmatch(
                r"\s*(?:(ISSN|ISBN)(?:-1[03])?[\s:]*)?(\d[\d\s-]*[\dX])\s*(?:\((ISSN|ISBN)\))?\s*",
                part, re.I,
            )
            if not match:
                continue
            if match[1] and match[3] and match[1].upper() != match[3].upper():
                continue
            declared = (match[1] or match[3] or "").upper()
            compact = re.sub(r"[\s-]", "", match[2]).upper()
            if declared != "ISBN" and re.fullmatch(r"\d{7}[\dX]", compact):
                identifiers["ISSN"].append(match[2])
            elif declared != "ISSN" and re.fullmatch(r"(?:\d{9}[\dX]|97[89]\d{10})", compact):
                identifiers["ISBN"].append(match[2])
    for key, values in identifiers.items():
        if values:
            record[key] = _joined(values)


def _pubmed_details(record, types, ids, keywords, grants, corrections):
    _pages(record, record.get("PG"))
    for name, items in (
        ("article_ids", ids), ("publication_types", types), ("keyword_details", keywords),
        ("grant_details", grants), ("correction_details", corrections),
    ):
        if items:
            record[name] = _json_text(items)
    type_labels = {label.casefold() for label in types}
    relations = {item["type"].casefold() for item in corrections}
    if "retracted publication" in type_labels or "retractionin" in relations:
        record["Retraction Status"] = "Retracted"
    elif "retraction of publication" in type_labels or "retractionof" in relations:
        record["Retraction Status"] = "Retraction notice"


_MEDLINE = re.compile(r"^([A-Z][A-Z0-9]{1,4})[ \t]*-[ \t]*(.*)$")
_RIS = re.compile(r"^([A-Z][A-Z0-9])[ \t]+-[ \t]*(.*)$")
_RELATIONS = {
    "RIN": "RetractionIn", "ROF": "RetractionOf", "EIN": "ErratumIn", "EFR": "ErratumFor",
    "ECI": "ExpressionOfConcernIn", "ECF": "ExpressionOfConcernFor", "CIN": "CommentIn",
    "CON": "CommentOn", "CRI": "CorrectedandRepublishedIn", "CRF": "CorrectedandRepublishedFrom",
    "RPI": "RepublishedIn", "RPF": "RepublishedFrom", "UIN": "UpdateIn", "UOF": "UpdateOf",
}


def _tagged_record(fields, medline):
    values = {}
    ids, keywords, grants, corrections = [], [], [], []
    owner = ""
    for tag, parts in fields:
        value = " ".join(parts).strip()
        if medline:
            if tag == "OTO":
                owner = value
            elif tag == "OT":
                keywords.append({"owner": owner or None, "term": value})
                if owner != "NOTNLM":
                    tag = "Other Terms"
            elif tag in {"PMID", "PMC"}:
                ids.append({"source": "pubmed" if tag == "PMID" else "pmc", "value": value})
            elif tag in {"AID", "LID"}:
                if match := re.fullmatch(r"(.+?)\s*\[([\w-]+)\]", value):
                    source = match[2].lower()
                    identifier = {"source": source, "value": match[1]}
                    if identifier not in ids:
                        ids.append(identifier)
                    if source == "doi":
                        values.setdefault("DOI", [match[1]])
            elif tag == "GR":
                grant = {"raw": value}
                parts = value.split("/")
                if len(parts) == 4:
                    grant.update(zip(("id", "acronym", "agency", "country"),
                                     (s.strip() or None for s in parts)))
                grants.append(grant)
            elif tag in _RELATIONS:
                pmid = re.search(r"\bPMID:\s*(\d+)", value, re.I)
                corrections.append({"type": _RELATIONS[tag], "pmid": pmid[1] if pmid else None,
                                    "source": value, "note": None})
        values.setdefault(tag, []).append(value)
    record = {key: _joined(parts) for key, parts in values.items()}
    for key in (("DP",) if medline else ("PY", "Y1")):
        if key in record:
            date = record[key]
            record[key] = _year(date)
            if medline or date != record[key]:
                record[f"{key} raw"] = date
    if medline:
        _pubmed_details(record, values.get("PT", []), ids, keywords, grants, corrections)
    else:
        _serial_identifiers(record, values.get("SN", []))
    return record


def _tagged(text, *, medline):
    """Keep repeated fields distinct from wrapped lines of the same field."""
    pattern, first = (_MEDLINE, "PMID") if medline else (_RIS, "TY")
    fields = []
    for line_no, line in enumerate(io.StringIO(text, newline=None), 1):
        line = line.rstrip()
        if not line:
            continue
        match = pattern.fullmatch(line)
        if not match:
            if not fields or not line[0].isspace():
                raise ValueError(f"Malformed tagged record at line {line_no}.")
            fields[-1][1].append(line.strip())
            continue
        tag, value = match.groups()
        if tag == first:
            if fields:
                if not medline:
                    raise ValueError(f"Missing RIS end marker before line {line_no}.")
                yield _tagged_record(fields, medline)
                fields = []
            if not value or (medline and not value.isdigit()):
                raise ValueError(f"Invalid {first} at line {line_no}.")
        elif not fields:
            raise ValueError(f"Expected {first} at line {line_no}.")
        elif not medline and tag == "ER":
            yield _tagged_record(fields, medline)
            fields = []
            continue
        fields.append((tag, [value]))
    if fields:
        if not medline:
            raise ValueError("Missing RIS end marker (ER).")
        yield _tagged_record(fields, medline)


def _texts(node, path):
    return _joined("".join(item.itertext()) for item in node.findall(path))


def _xml_identifiers(node, path="Identifier", source="Source"):
    return [{"source": child.get(source), "value": child.text.strip()}
            for child in node.findall(path) if child.text and child.text.strip()]


def _identifier(identifiers, source):
    return next((item["value"] for item in identifiers
                 if (item["source"] or "").casefold() == source), None)


def _xml_authors(article):
    authors = []
    for position, node in enumerate(article.findall("AuthorList/Author"), 1):
        surname = node.findtext("LastName")
        initials = node.findtext("Initials")
        forename = node.findtext("ForeName")
        collective = _texts(node, "CollectiveName")
        ids = _xml_identifiers(node)
        details = {
            "position": position,
            "name": collective or ", ".join(filter(None, (surname, forename or initials))),
            "raw_name": collective or ", ".join(filter(None, (surname, initials or forename))),
            "collective": bool(collective), "orcid": _identifier(ids, "orcid"),
            "author_ids": ids, "affiliations": [],
        }
        corresponding = (node.get("Corresponding") or node.findtext("CorrespondingAuthor") or "").lower()
        if corresponding in {"yes", "y", "true", "1", "no", "n", "false", "0"}:
            details["is_corresponding"] = corresponding in {"yes", "y", "true", "1"}
        for info in node.findall("AffiliationInfo"):
            institution_ids = _xml_identifiers(info)
            details["affiliations"].append({
                "raw": _texts(info, "Affiliation"), "institution_ids": institution_ids,
                "ror": _identifier(institution_ids, "ror"), "country": info.findtext("Country"),
            })
        authors.append(details)
    return authors


def _xml_date(node, path):
    date = node.find(path)
    if date is None:
        return None
    fields = ("Year", "Month", "Day", "Season")
    return date.findtext("MedlineDate") or " ".join(filter(None, (date.findtext(k) for k in fields))) or None


def _pubmed_article(record):
    article = record.find("MedlineCitation/Article")
    citation = record.find("MedlineCitation")
    if article is None or not citation.findtext("PMID", "").strip().isdigit():
        raise ValueError("PubMed XML article is missing its PMID or Article element.")
    ids = _xml_identifiers(record, "PubmedData/ArticleIdList/ArticleId", "IdType")
    if not _identifier(ids, "pubmed"):
        ids.append({"source": "pubmed", "value": citation.findtext("PMID").strip()})
    for location in article.findall("ELocationID"):
        if location.get("ValidYN") == "N" or not (location.text or "").strip():
            continue
        item = {"source": location.get("EIdType"), "value": location.text.strip()}
        if item not in ids:
            ids.append(item)
    issue = _xml_date(article, "Journal/JournalIssue/PubDate")
    online = (_xml_date(article, "ArticleDate[@DateType='Electronic']")
              or _xml_date(record, "PubmedData/History/PubMedPubDate[@PubStatus='epublish']"))
    printed = (_xml_date(article, "ArticleDate[@DateType='Print']")
               or _xml_date(record, "PubmedData/History/PubMedPubDate[@PubStatus='ppublish']"))
    medium = article.find("Journal/JournalIssue")
    if (medium is not None and medium.get("CitedMedium") == "Print") or article.get("PubModel") == "Print":
        printed = printed or issue
    elif (medium is not None and medium.get("CitedMedium") == "Internet") or article.get("PubModel") == "Electronic":
        online = online or issue
    publication_date = issue or online or printed or _xml_date(article, "ArticleDate")
    keywords = [
        {"owner": owner.get("Owner"), "term": "".join(term.itertext()).strip()}
        for owner in citation.findall("KeywordList") for term in owner.findall("Keyword")
    ]
    grants = [
        {"id": grant.findtext("GrantID"), "agency": grant.findtext("Agency"),
         "country": grant.findtext("Country"), "acronym": grant.findtext("Acronym")}
        for grant in article.findall("GrantList/Grant")
    ]
    corrections = [
        {"type": item.get("RefType", ""), "pmid": item.findtext("PMID"),
         "source": item.findtext("RefSource"), "note": item.findtext("Note")}
        for item in citation.findall("CommentsCorrectionsList/CommentsCorrections")
    ]
    types = [item.text for item in article.findall("PublicationTypeList/PublicationType") if item.text]
    result = {
        "PMID": citation.findtext("PMID"),
        "TI": _texts(article, "ArticleTitle"),
        "AB": _texts(article, "Abstract/AbstractText"),
        "JT": article.findtext("Journal/Title"),
        "TA": article.findtext("Journal/ISOAbbreviation"),
        "IS": article.findtext("Journal/ISSN"),
        "DP": _year(publication_date),
        "DP raw": publication_date, "DEP": online, "Print Date": printed,
        "IP": article.findtext("Journal/JournalIssue/Issue"),
        "VI": article.findtext("Journal/JournalIssue/Volume"),
        "PG": article.findtext("Pagination/MedlinePgn"),
        "PT": _joined(types),
        "LA": _texts(article, "Language"),
        "GR": _joined(grant["agency"] for grant in grants),
        "CN": _texts(article, "AuthorList/Author/CollectiveName"),
        "AD": _texts(article, "AuthorList/Author/AffiliationInfo/Affiliation"),
        "AUID": _texts(article, "AuthorList/Author/Identifier"),
        "MH": _texts(citation, "MeshHeadingList/MeshHeading/DescriptorName"),
        "OT": _joined(k["term"] for k in keywords if k["owner"] == "NOTNLM"),
        "Other Terms": _joined(k["term"] for k in keywords if k["owner"] != "NOTNLM"),
        "DOI": _identifier(ids, "doi"),
        "PMC": _identifier(ids, "pmc") or _identifier(ids, "pmcid"),
        "RF": citation.findtext("NumberOfReferences"),
    }
    _pubmed_details(result, types, ids, keywords, grants, corrections)
    authors = _xml_authors(article)
    if authors:
        result["author_details"] = _json_text(authors)
        result["AU"] = _joined(author["raw_name"] for author in authors if not author["collective"])
        result["FAU"] = _joined(author["name"] for author in authors if not author["collective"])
    references = []
    for position, item in enumerate(record.findall("PubmedData/ReferenceList//Reference"), 1):
        ref_ids = _xml_identifiers(item, "ArticleIdList/ArticleId", "IdType")
        references.append({
            "position": position, "raw": _texts(item, "Citation"), "ids": ref_ids,
            "doi": _identifier(ref_ids, "doi"), "pmid": _identifier(ref_ids, "pubmed"),
        })
    if references:
        result["reference_details"] = _json_text(references)
        result["CR"] = _joined(ref["raw"] for ref in references)
        result["RF"] = result["RF"] or str(len(references))
    return {key: value for key, value in result.items() if value is not None}


def _pubmed_xml(text):
    # Accept the NLM public document declaration but never load external data
    # or expand entities. Discard each article before reading the next.
    try:
        depth = 0
        for event, node in ElementTree.iterparse(io.StringIO(text), events=("start", "end")):
            if event == "start":
                depth += 1
                if depth == 1:
                    if node.tag not in {"PubmedArticleSet", "PubmedArticle"}:
                        raise ValueError("Expected a PubMed XML article set.")
                    root = node
                    article_depth = 2 if node.tag == "PubmedArticleSet" else 1
                if depth == article_depth and node.tag != "PubmedArticle":
                    raise ValueError(f"Unsupported PubMed XML record: {node.tag}.")
            else:
                if depth == article_depth:
                    yield _pubmed_article(node)
                    node.clear()
                    root.clear()
                depth -= 1
    except (ParseError, DefusedXmlException) as exc:
        raise ValueError("Unsafe or malformed PubMed XML.") from exc


_ENTRY = re.compile(r"@([A-Za-z][\w-]*)\s*([({])")
_FIELD = re.compile(r"([\w.:-]+)\s*=\s*")
_SPACE = re.compile(r"(?:\s+|%[^\n]*)*")
_BARE = re.compile(r"[\w.:-]+")
_AND = re.compile(r"\s+and\s+", re.IGNORECASE)


def _literal(text, pos):
    """Scan a quoted or balanced BibTeX literal without executing TeX."""
    opening = text[pos]
    close = {"{": "}", "(": ")", '"': '"'}[opening]
    start = pos = pos + 1
    depth = 0
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if not depth and char == close:
            return text[start:pos], pos + 1
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                break
        pos += 1
    raise ValueError("Unbalanced BibTeX field.")


def _bib_value(text, pos):
    # Literal concatenation is safe; user-defined macro expansion is not.
    parts = []
    while pos < len(text):
        if text[pos] in '{"':
            part, pos = _literal(text, pos)
        else:
            match = _BARE.match(text, pos)
            if not match:
                break
            part, pos = match[0], match.end()
        parts.append(part)
        pos = _SPACE.match(text, pos).end()
        if not text.startswith("#", pos):
            return "".join(parts), pos
        pos = _SPACE.match(text, pos + 1).end()
    raise ValueError("Malformed BibTeX field.")


def _bib_authors(value):
    # Ignore 'and' inside collective names such as {Science and Technology Group}.
    pos = 0
    parts = []
    while pos < len(value):
        if value[pos] == "{":
            group, pos = _literal(value, pos)
            parts.append(group)
        elif match := _AND.match(value, pos):
            parts.append("; ")
            pos = match.end()
        else:
            parts.append(value[pos])
            pos += 1
    return "".join(parts)


def _bibtex(text):
    pos = _SPACE.match(text).end()
    while pos < len(text):
        entry = _ENTRY.match(text, pos)
        if not entry:
            raise ValueError(f"Expected a BibTeX entry at character {pos + 1}.")
        kind = entry[1].lower()
        if kind == "comment":
            _, pos = _literal(text, entry.end() - 1)
            pos = _SPACE.match(text, pos).end()
            continue
        if kind in {"preamble", "string"}:
            raise ValueError("Please export BibTeX with literal fields, without macros or preambles.")
        close = "}" if entry[2] == "{" else ")"
        pos = text.find(",", entry.end())
        key = text[entry.end():pos].strip()
        if pos < 0 or not key or any(c in key for c in "{}()="):
            raise ValueError("Missing or invalid BibTeX citation key.")
        record = {"entry_type": kind, "citation_key": key}
        pos = _SPACE.match(text, pos + 1).end()
        while not text.startswith(close, pos):
            field = _FIELD.match(text, pos)
            if not field or field[1].lower() in record:
                raise ValueError(f"Invalid or duplicate BibTeX field at character {pos + 1}.")
            name = field[1].lower()
            value, pos = _bib_value(text, field.end())
            if name in {"author", "editor"}:
                value = _bib_authors(" ".join(value.split()))
            record[name] = " ".join(value.split())
            if text.startswith(",", pos):
                pos = _SPACE.match(text, pos + 1).end()
            elif not text.startswith(close, pos):
                raise ValueError("Missing comma or closing delimiter in BibTeX entry.")
        _pages(record, record.get("pages"))
        yield record
        pos = _SPACE.match(text, pos + 1).end()


def _abstract(index):
    """Reconstruct an OpenAlex abstract without allocating by highest offset."""
    if not isinstance(index, dict):
        raise ValueError("Invalid OpenAlex abstract index.")
    words = {}
    size = 0
    for word, offsets in index.items():
        if not isinstance(offsets, list):
            raise ValueError("Invalid OpenAlex abstract offsets.")
        # A small index with a long token and many offsets can otherwise
        # expand to gigabytes of repeated text.
        size += (len(word) + 1) * len(offsets)
        if size > 1_000_000:
            raise ValueError("The reconstructed abstract exceeds one million characters.")
        for offset in offsets:
            if type(offset) is not int or offset < 0 or offset in words:
                raise ValueError("Invalid or duplicate OpenAlex abstract offset.")
            words[offset] = word
    return " ".join(words[key] for key in sorted(words)) or None


def _objects(value, field):
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"Expected a list of objects in {field}.")
    return value


def _json_row(row):
    if not isinstance(row, dict) or not row:
        raise ValueError("Each JSON publication must be a non-empty object.")
    # Keep source columns (including unknown fields) available to the importer.
    result = {
        key: _json_text(value)
        if isinstance(value, (list, dict)) else value
        for key, value in row.items()
    }
    if not ({"authorships", "primary_location", "abstract_inverted_index",
             "referenced_works", "publication_year"} & row.keys()):
        return result
    ids = row.get("ids")
    if isinstance(ids, dict):
        for field, key in (("id", "openalex"), ("doi", "doi")):
            if not result.get(field) and isinstance(ids.get(key), str):
                result[field] = ids[key]
    authors = _objects(row.get("authorships"), "authorships")
    names, full_names, addresses = [], [], []
    for item in authors:
        author = item.get("author") or {}
        if not isinstance(author, dict):
            raise ValueError("Invalid OpenAlex author object.")
        display = author.get("display_name")
        raw = item.get("raw_author_name")
        for value in (display, raw, author.get("id"), author.get("orcid")):
            if value is not None and not isinstance(value, str):
                raise ValueError("Invalid OpenAlex author name or identifier.")
        if item.get("is_corresponding") is not None and not isinstance(item["is_corresponding"], bool):
            raise ValueError("Invalid OpenAlex corresponding author flag.")
        for inst in _objects(item.get("institutions"), "institutions"):
            for field in ("display_name", "id", "ror", "country_code"):
                if inst.get(field) is not None and not isinstance(inst[field], str):
                    raise ValueError("Invalid OpenAlex institution metadata.")
        names.append(raw or display)
        full_names.append(display or raw)
        raw_addresses = item.get("raw_affiliation_strings") or []
        if not isinstance(raw_addresses, list) or not all(isinstance(s, str) for s in raw_addresses):
            raise ValueError("Invalid OpenAlex affiliation list.")
        addresses.extend(raw_addresses)
    location = row.get("primary_location") or {}
    if not isinstance(location, dict):
        raise ValueError("Invalid OpenAlex primary location.")
    source = location.get("source") or {}
    biblio = row.get("biblio") or {}
    if not isinstance(source, dict) or not isinstance(biblio, dict):
        raise ValueError("Invalid OpenAlex source or bibliographic metadata.")
    if row.get("abstract_inverted_index"):
        result.setdefault("abstract", _abstract(row["abstract_inverted_index"]))
    if isinstance(row.get("funders"), list):
        if "funder_details" in row:
            raise ValueError("OpenAlex export contains a conflicting funder_details column.")
        result["funder_details"] = result["funders"]
        result["funders"] = _joined(
            item.get("display_name") for item in _objects(row["funders"], "funders"))
    issn = source.get("issn")
    extra = {
        "title": row.get("display_name"),
        "authors": _joined(names),
        "author_full_names": _joined(full_names),
        "affiliations": _joined(addresses),
        "source_title": source.get("display_name"),
        "issn": _joined(issn) if isinstance(issn, list) else issn,
        **{key: biblio.get(key) for key in ("volume", "issue", "first_page", "last_page")},
    }
    for key, value in extra.items():
        if value and not result.get(key):
            result[key] = value
    return result


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field.")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON number: {value}.")


def _json_records(text):
    """Decode one JSON object per line, or a single JSON object/array."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    first, end = decoder.raw_decode(text)
    nonspace = re.compile(r"\S")
    if nonspace.search(text, end):
        def lines():
            yield first
            last = end
            while match := nonspace.search(text, last):
                start = match.start()
                if text.find("\n", last, start) < 0 and text.find("\r", last, start) < 0:
                    raise ValueError("Expected one JSON record per line.")
                row, last = decoder.raw_decode(text, start)
                yield row

        return lines(), "JSON Lines"
    if isinstance(first, dict) and "results" in first:
        if not isinstance(first["results"], list):
            raise ValueError("JSON results must be an array of publications.")
        first = first["results"]
    return first if isinstance(first, list) else [first], "JSON"


def _frame(rows):
    # Reject pathological width before pandas rectangularizes sparse records.
    fields = set()
    records = []
    for row in rows:
        for value in (*row.keys(), *row.values()):
            if isinstance(value, str) and _INVALID_TEXT.search(value):
                raise ValueError("Invalid control or Unicode character in the publication record.")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Invalid non-finite numeric value in the publication record.")
        fields.update(row)
        if len(fields) > 1024 or len(fields) * (len(records) + 1) > 20_000_000:
            raise ValueError("Too many fields or records; split the export into smaller files.")
        records.append(row)
    if not records:
        raise ValueError("No publication records were found.")
    return pd.DataFrame.from_records(records)


_INVALID_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]")
_SCOPUS_HEADER = re.compile(
    r"Scopus[ \t]*[\r\n]\s*EXPORT DATE:[ \t]*([^\r\n]{1,100})(?:[\r\n]+|$)", re.I,
)


def read_native(text: str) -> tuple[pd.DataFrame, str] | None:
    """Return records and format, or None to try a tabular or WoS reader."""
    text = text.lstrip("\ufeff \t\r\n")
    if not text:
        return None
    # Scopus uses the same export header for two different file structures.
    if header := _SCOPUS_HEADER.match(text):
        body = text[header.end():].lstrip()
        if not body or not header[1].strip():
            raise ValueError("Incomplete Scopus export. Include the export date and publication records.")
        if body.startswith(("@", "%")):
            frame, kind = _frame(_bibtex(body)), "BibTeX"
        else:
            from .scopus_text import read_scopus_text

            frame, kind = _frame(read_scopus_text(body)), "Scopus plain text"
        frame.attrs["preamble"] = "Scopus"
        if not any(key.casefold().replace("_", " ") == "export date" for key in frame):
            frame["Export date"] = header[1].strip()
        return frame, kind
    if re.match(r"PMID[ \t]*-", text):
        return _frame(_tagged(text, medline=True)), "MEDLINE"
    if re.match(r"TY[ \t]+-", text):
        return _frame(_tagged(text, medline=False)), "RIS"
    if text.startswith("<"):
        return _frame(_pubmed_xml(text)), "PubMed XML"
    if text.startswith(("@", "%")) and _ENTRY.match(text, _SPACE.match(text).end()):
        return _frame(_bibtex(text)), "BibTeX"
    if text.startswith(("{", "[")):
        try:
            records, fmt = _json_records(text)
            return _frame(_json_row(item) for item in records), fmt
        except (json.JSONDecodeError, RecursionError, OverflowError) as exc:
            raise ValueError("Invalid JSON or JSON Lines publication export.") from exc
    return None
