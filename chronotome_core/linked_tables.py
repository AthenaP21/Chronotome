"""Publication-linked observations from each retained paper's original source rows."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate
import json
import math
import re

import pandas as pd

from .entity_resolution import canonicalize_country_name, extract_country
from .import_profiles import identifiers_by_row, _key
from .io import normalize_doi
from .preprocessing import DATABASE_DISPLAY_NAMES, clean_wos_authors


def source_identity(files, crosswalk):
    """Fingerprint only incomplete, unmatchable rows, independently of upload order and name."""
    ends = list(accumulate(len(f["frame"]) for f in files))
    first = {}
    if not isinstance(crosswalk, range):
        for raw_index, position in enumerate(crosswalk):
            first.setdefault(position, raw_index)

    def identity(position):
        index = first.get(position, position)
        which = bisect_right(ends, index)
        item = files[which]
        row = item["frame"].iloc[index - (ends[which - 1] if which else 0)]
        values = {k: str(v) for k, v in row.items() if not pd.isna(v)}
        return sha256(json.dumps([item["database"], values], sort_keys=True).encode()).hexdigest()

    return identity


# Keep the long, potentially very large tables narrow. File ID + Source row
# locates the precise source observation even for repeated upload names.
_KEYS = ("Chronotome_ID", "File ID", "Source row")
_SOURCE_FIELDS = (
    "Title", "Abstract", "Author Keywords", "Keywords Plus", "Scopus Indexed Keywords",
    "Affiliations", "Source Title", "Publication Year", "DOI", "Authors", "Author Full Names",
)
_COLUMNS = {
    "provenance": ("Database", "Source Files", "Collection", "Query", "Retrieval Date",
                   "Date basis", "Source URL"),
    "publication_identifiers": ("Identifier type", "Identifier"),
    "authors": ("Position", "Original name", "Author Full Names", "Author Identifiers", "ORCID",
                "Collective", "Corresponding"),
    "affiliations": ("Affiliation ID", "Original address", "Standardized Institution", "Institution Identifier",
                     "ROR", "Institution Country"),
    "author_affiliations": ("Author position", "Affiliation ID"),
    "citation_observations": ("Database", "Retrieval Date", "Cited by", "FWCI", "Field Citation Ratio",
                              "Relative Citation Ratio", "Altmetric Score"),
    "annual_citations": ("Year", "Cited by"),
    "references": ("Position", "Cited Reference Raw", "Referenced Work ID", "DOI", "PMID", "Other IDs"),
    "funding": ("Organization", "Grant Identifier", "Funding Country", "Acknowledgements"),
    "classifications": ("Vocabulary", "Term", "Identifier", "Score"),
    "keywords": ("Vocabulary", "Term", "Identifier", "Score", "Owner"),
    "correction_relationships": ("Relationship", "Related PMID", "Source", "Note"),
    "additional_fields": ("Source field", "Value"),
    "source_metadata": _SOURCE_FIELDS,
}

# Scalar observations kept separately from the compact analytical dataset.
_DETAILS = {
    "Publication Date": ("DP raw", "Publication Date", "PY raw", "Y1 raw", "date"),
    "Online Publication Date": ("DEP", "Publication Date (online)", "Online Publication Date"),
    "Print Publication Date": ("Print Date", "Publication Date (print)", "Print Publication Date"),
    "Publication Type Raw": ("Publication Type", "PT", "type", "TY", "entry_type"),
    "Document Subtype Raw": ("Document Type", "type_crossref", "publication_types", "DT", "subtype"),
    "Open Access Status": ("Open Access Status", "open_access.oa_status", "oa_status"),
    "Open Access URL": ("Open Access URL", "open_access.oa_url", "oa_url"),
    "Retraction Status": ("Retraction Status", "is_retracted"),
    "Bibliographic citation string": ("Citation",),
    "First Author": ("First Author",),
    "Database Entry Date": ("Create Date", "EDAT"),
    "NIHMS ID": ("NIHMS ID", "MID"),
    "Collective Authors": ("CN", "Collective Authors"),
    "Corresponding Authors": ("Corresponding Author", "Corresponding Authors"),
    "Author Identifiers": ("AUID", "Author Identifiers", "Author(s) ID", "Researcher IDs"),
    "ORCID": ("ORCID", "ORCIDs", "OI"),
    "Institution Identifiers": ("GRID IDs", "Institution Identifiers"),
    "ROR Identifiers": ("ROR Identifiers", "ROR IDs", "ROR"),
    "Institution Countries": ("Country of Research organization", "Countries of Research Organizations",
                              "Research Organizations - Countries", "Institution Countries",
                              "Authors Affiliations - Country of Research organization"),
    "Standardized Institutions": ("Research Organizations - standardized", "Standardized Institutions",
                                  "Authors Affiliations - Name of Research organization"),
    "Funding Countries": ("Funder Country", "Funding Countries"),
}


@lru_cache(maxsize=2048)
def _label(name):
    return _key(name)


def _text(x):
    if x is None or pd.isna(x):
        return None
    return str(x).strip() or None


def _number(value):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _count(value):
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def _json(value, default):
    if not isinstance(value, str) or not value.startswith(("[", "{")):
        return default
    try:
        obj = json.loads(value)
    except (ValueError, RecursionError):
        return default
    return obj if isinstance(obj, type(default)) else default


def _parts(value):
    if not value:
        return []
    return [s.strip() for s in value.split(";") if s.strip()]


def _objects(value):
    return [item for item in _json(value, []) if isinstance(item, dict)]


def _values(ids):
    return "; ".join(str(entry["value"]) for entry in ids if entry.get("value")) or None


_ORCID = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b", re.I)


def _orcid(value):
    match = _ORCID.search(value or "")
    return match[0].upper() if match else None


class _Record:
    """A single source row, with both native labels and approved field mappings."""

    def __init__(self, item, row, labels, keys, tables):
        self.raw = row
        self.labels = labels
        self.item = item
        self.keys = keys
        self.tables = tables
        self.used = set()
        self.db = item["database"]

    def get(self, *names):
        for name in names:
            column = self.labels.get(_label(name))
            if column is not None and (value := _text(self.raw[column])) is not None:
                self.used.add(column)
                return value
        return None

    def mapped(self, target):
        for column in self.item["targets"].get(target, ()):
            if (value := _text(self.raw[column])) is not None:
                return value
        return None

    def add(self, table, *values):
        self.tables[table].append((*self.keys, *values))

    def publish(self):
        source = DATABASE_DISPLAY_NAMES[self.db]
        supplied = self.get("Retrieval Date", "Export date", "Date retrieved")
        date = supplied or self.item["timestamp"][:10]
        url = self._identifiers()
        self.add("provenance", source, self.item["name"], self.item["collection"], self.item["query"] or None,
                 date, "Source metadata" if supplied else "Import date (UTC)", url)
        self.add("citation_observations", source, date, _number(self.mapped("Cited by")),
                 _number(self.get("FWCI")), _number(self.get("FCR", "Field Citation Ratio")),
                 _number(self.get("RCR", "Relative Citation Ratio")), _number(self.get("Altmetric", "Altmetric Score")))
        if self.db == "OpenAlex":
            # The abstract has already been reconstructed by the JSON reader.
            if self.item["format"] in {"JSON", "JSON Lines"} and self.mapped("Abstract"):
                self.used.add("abstract_inverted_index")
            for entry in _objects(self.get("counts_by_year")):
                year, count = _count(entry.get("year")), _count(entry.get("cited_by_count"))
                if year and count is not None:
                    self.add("annual_citations", year, count)
        details = {name: self.get(*fields) for name, fields in _DETAILS.items()}
        oa = self.get("Open Access")
        access = _json(oa, {})
        if access:
            details["Open Access Status"] = access.get("oa_status")
            details["Open Access URL"] = access.get("oa_url")
        elif oa:
            details["Open Access Status"] = oa
        if self.db == "PubMed" and details["Author Identifiers"]:
            details["ORCID"] = "; ".join(_ORCID.findall(details["Author Identifiers"])) or details["ORCID"]
        details["Linked Reference Count"] = self._references()
        self._authors(details)
        self._terms()
        self._funding()
        for relation in _objects(self.get("correction_details")):
            self.add("correction_relationships", relation.get("type"), relation.get("pmid"),
                     relation.get("source"), relation.get("note"))
        if extra := self.get("Correction Relationships"):
            self.add("correction_relationships", None, None, extra, None)
        if any(value is not None for value in details.values()):
            self.tables["publication_details"].append({**dict(zip(_KEYS, self.keys)),
                **{k: v for k, v in details.items() if v is not None}})
        for col in self.item["unmapped"]:
            if col not in self.used and (value := _text(self.raw[col])) is not None:
                self.add("additional_fields", col, value)

    def _identifiers(self):
        ids = _json(self.get("ids"), {}) if self.db == "OpenAlex" else {}
        identifiers = {}
        doi = normalize_doi(self.mapped("DOI"))
        if pd.notna(doi):
            identifiers["DOI"] = doi
        for key, fields in (("PMID", ("PMID", "ids.pmid", "PubMed ID")), ("PMCID", ("PMC", "PMCID", "ids.pmcid"))):
            value = self.get(*fields) or ids.get(key.lower())
            if value:
                identifiers[key] = str(value).rstrip("/").rsplit("/", 1)[-1].removesuffix(".0")
        for entry in _objects(self.get("article_ids")):
            source = entry.get("source") or "Other"
            key = {"pubmed": "PMID", "pmc": "PMCID", "pmcid": "PMCID", "doi": "DOI"}.get(source.lower(), source)
            if entry.get("value"):
                identifiers.setdefault(key, entry["value"])
        url = self.get("Source URL", "Dimensions URL", "UR", "URL", "Link")
        # Never treat a WoS-style UT as a WoS accession solely because of its tag.
        native = self.item["identifiers"].get(self.keys[-1], {})
        for (name, code), column in native.items():
            identifiers.setdefault(name, code)
            self.used.add(column)
        if self.db == "PubMed" and identifiers.get("PMID", "").isdigit():
            url = url or f"https://pubmed.ncbi.nlm.nih.gov/{identifiers['PMID']}/"
        if self.db == "OpenAlex" and "OpenAlex ID" in identifiers:
            url = url or "https://openalex.org/" + identifiers["OpenAlex ID"]
        for key, value in dict.fromkeys([*identifiers.items(), *native]):
            self.add("publication_identifiers", key, value)
        return url

    def _authors(self, details):
        affiliations = {}

        def address(position=None, raw=None, name=None, identifier=None, ror=None, country=None):
            country = canonicalize_country_name(country or extract_country(raw)) or country
            key = (raw, name, identifier, ror, country)
            if not any(key):
                return
            if key not in affiliations:
                affiliations[key] = len(affiliations) + 1
                self.add("affiliations", affiliations[key], *key)
            if position:
                self.add("author_affiliations", position, affiliations[key])

        xml = _objects(self.get("author_details")) if self.item["format"] == "PubMed XML" else []
        authorships = _objects(self.get("authorships")) if self.db == "OpenAlex" else []
        if xml:
            for author in xml:
                pos = author["position"]
                self.add("authors", pos, author.get("raw_name"), author.get("name"),
                         _values(author["author_ids"]), _orcid(author["orcid"]),
                         author["collective"], author.get("is_corresponding"))
                for info in author["affiliations"]:
                    address(pos, info["raw"], identifier=_values(info["institution_ids"]),
                            ror=info["ror"], country=info["country"])
        elif authorships:
            for pos, entry in enumerate(authorships, 1):
                author = entry.get("author") or {}
                self.add("authors", pos, entry.get("raw_author_name"), author.get("display_name"),
                         author.get("id"), _orcid(author.get("orcid")), None, entry.get("is_corresponding"))
                # The two lists have no guaranteed positional correspondence.
                for raw in entry.get("raw_affiliation_strings") or []:
                    address(pos, raw)
                for inst in entry.get("institutions") or []:
                    if isinstance(inst, dict):
                        address(pos, name=inst.get("display_name"), identifier=inst.get("id"),
                                ror=inst.get("ror"), country=inst.get("country_code"))
        else:
            full = self.mapped("Author Full Names")
            names = full or self.mapped("Authors")
            if not full and (self.db == "WoS" or (self.db == "PubMed" and self.item["format"] == "CSV")):
                names = clean_wos_authors(names)
            names = _parts(names)
            collective = _parts(details["Collective Authors"])
            for index, name in enumerate(names, 1):
                self.add("authors", index, name, name if full else None,
                         None, None, name in collective if collective else None, None)
            for name in collective:
                if name not in names:
                    self.add("authors", None, name, name, None, None, True, None)
            # Do not infer author links from parallel flat lists.
            addresses = self.mapped("Affiliations")
            if addresses != details["Standardized Institutions"]:
                for raw in _parts(addresses):
                    address(raw=raw)
            for name in _parts(details["Standardized Institutions"]):
                address(name=name)

    def _terms(self):
        def terms(vocab, value, *, classification=False, owner=None):
            if not value:
                return
            elements = _json(value, [])
            if not elements and value.startswith("{"):
                elements = [_json(value, {})]
            if not elements and not value.startswith("["):
                elements = _parts(value)
            for element in elements:
                info = element if isinstance(element, dict) else {}
                term = (info.get("display_name") or info.get("descriptor_name") or info.get("name")
                        or (element if isinstance(element, str) else None))
                if not term:
                    continue
                args = (vocab, term, info.get("id") or info.get("descriptor_ui"), _number(info.get("score")))
                if classification:
                    self.add("classifications", *args)
                else:
                    self.add("keywords", *args, owner)

        keywords = _objects(self.get("keyword_details")) if self.db == "PubMed" else []
        if keywords:
            for entry in keywords:
                owner = entry.get("owner")
                terms("Author Keywords" if owner == "NOTNLM" else "Other Keywords",
                      entry.get("term"), owner=owner)
        else:
            terms("Author Keywords", self.mapped("Author Keywords"))
            terms("Other Keywords", self.get("Other Terms", "Other Keywords"))
        for name in ("Keywords Plus", "Scopus Indexed Keywords"):
            terms(name, self.mapped(name))
        terms("MeSH", self.get("MH", "MeSH Terms", "mesh"), classification=True)
        if self.db == "OpenAlex":
            terms("OpenAlex Keywords", self.get("keywords", "OpenAlex Keywords", "DE", "KW"))
            terms("OpenAlex Topics", self.get("topics", "OpenAlex Topics"), classification=True)
            terms("Primary OpenAlex Topic", self.get("primary_topic", "Primary OpenAlex Topic"), classification=True)
        elif self.item["format"] in {"BibTeX", "RIS"} and not (
            {"KW", "keywords"} & self.item["mapping"].keys()
        ):
            terms("Other Keywords", self.get("KW", "keywords"))
        terms("Fields of Research", self.get("Fields of Research", "Fields of Research (ANZSRC 2020)",
              "ANZSRC 2020", "FoR 2020"), classification=True)
        terms("SDGs", self.get("Sustainable Development Goals", "SDGs"), classification=True)

    def _references(self):
        references = _objects(self.get("reference_details")) if self.item["format"] == "PubMed XML" else []
        raw = self.mapped("Cited References Raw")
        linked = 0
        if references:
            for ref in references:
                linked += bool(ref["ids"])
                self.add("references", ref["position"], ref["raw"], None, ref["doi"], ref["pmid"],
                         json.dumps(ref["ids"], ensure_ascii=False) if ref["ids"] else None)
        elif raw:
            for index, reference in enumerate(_parts(raw), 1):
                doi = re.search(r"\b10\.\d{4,9}/[^\s]+", reference, re.I)
                pmid = re.search(r"\bPMID:?\s*(\d+)", reference, re.I)
                work_id = re.search(r"\b(?:pub\.\d+|W\d+|WOS:\w+|2-s2\.0-\d+)\b", reference, re.I)
                linked += bool(doi or pmid or work_id)
                self.add("references", index, reference, work_id[0] if work_id else None,
                         normalize_doi(doi[0]) if doi else None, pmid[1] if pmid else None, None)
        ids = self.get("referenced_works", "Referenced Work IDs")
        if ids:
            # A parallel identifier list describes the same bibliography, not extra citations.
            linked = 0
            values = _json(ids, []) if ids.startswith("[") else re.split(r"[,;|]\s*", ids)
            for index, value in enumerate(values, 1):
                if isinstance(value, str) and value.strip():
                    linked += 1
                    self.add("references", index, None, value.strip(), None, None, None)
        supplied = _count(self.get("referenced_works_count", "Linked Reference Count"))
        if supplied is not None:
            return supplied
        return linked if references or raw or ids else None

    def _funding(self):
        grants = _objects(self.get("grant_details")) if self.db == "PubMed" else []
        awards = _objects(self.get("awards", "grants")) if self.db == "OpenAlex" else []
        for grant in grants:
            self.add("funding", grant.get("agency"), grant.get("id") or grant.get("raw"), grant.get("country"), None)
        for award in awards:
            funder = award.get("funder")
            funder = funder if isinstance(funder, dict) else {}
            self.add("funding", funder.get("display_name") or award.get("funder_display_name"),
                     award.get("funder_award_id") or award.get("award_id") or award.get("id"),
                     funder.get("country_code") or award.get("funder_country"), None)
        funders = _objects(self.get("funder_details")) if self.db == "OpenAlex" else []
        for funder in funders:
            self.add("funding", funder.get("display_name"), None, funder.get("country_code"), None)
        if not (grants or funders or awards):
            for name in _parts(self.mapped("Funding Orgs") or self.get("Funders")):
                self.add("funding", name, None, None, None)
        for identifier in _parts(self.get("Supporting Grants", "Grant Identifiers")):
            self.add("funding", None, identifier, None, None)
        if notes := self.get("Acknowledgements", "Acknowledgments"):
            self.add("funding", None, None, None, notes)


_ID_NAMES = {"Scopus": "Scopus EID", "WoS": "WoS UID", "OpenAlex": "OpenAlex ID", "Dimensions": "Dimensions ID"}


def linked_tables_for(selected, crosswalk, row_ids, final, *, harmonized):
    """Emit source observations before discarding raw input, keyed to retained publications only."""
    retained = set(final["Chronotome_ID"])
    compare_sources = len({item["database"] for item in selected}) > 1
    retained_positions = []
    observations = defaultdict(list)
    offset = 0
    for item in selected:
        frame = item["frame"]
        targets = defaultdict(list)
        for column, target in item["mapping"].items():
            targets[target].append(column)
        identifiers = defaultdict(dict)
        for pos, provider, column, identifier in identifiers_by_row(frame, item["format"]):
            if provider == "OpenAlex":
                identifier = identifier.upper()
            elif provider == "WoS":
                identifier = identifier.upper()
            identifiers[pos][(_ID_NAMES[provider], identifier)] = column
        labels = {_key(label): label for label in frame}
        context = {**item, "targets": targets, "identifiers": identifiers,
                   "unmapped": [name for name in frame if name not in item["mapping"]]}
        for pos, values in enumerate(frame.itertuples(index=False, name=None), 1):
            paper_id = row_ids[crosswalk[offset + pos - 1]]
            if paper_id in retained:
                if compare_sources:
                    retained_positions.append(offset + pos - 1)
                keys = (paper_id, item["id"], pos)
                _Record(context, dict(zip(frame.columns, values)), labels, keys, observations).publish()
        offset += len(frame)
    result = {}
    for name, columns in _COLUMNS.items():
        if name == "source_metadata":
            # Keep source-local values, not the winning record's enriched metadata.
            # Slice only required columns and reuse the immutable text objects.
            if compare_sources and result["provenance"]["Database"].nunique() > 1:
                fields = harmonized.loc[:, list(columns)].take(retained_positions).reset_index(drop=True)
                result[name] = pd.concat([result["provenance"][list(_KEYS)], fields], axis=1)
            continue
        rows = observations.pop(name, [])
        table = pd.DataFrame.from_records(rows, columns=(*_KEYS, *columns))
        for column in ("File ID", "Database", "Vocabulary", "Identifier type"):
            if column in table and len(table) > 500:
                table[column] = table[column].astype("category")
        result[name] = table
    details = pd.DataFrame.from_records(observations.pop("publication_details", []))
    if not details.empty:
        result["publication_details"] = details
    return result
