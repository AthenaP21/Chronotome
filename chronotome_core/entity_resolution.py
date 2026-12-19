"""Institutional and geographic entity resolution from the Chronotome notebook."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry

from .affiliation_address_review import combined_address_review_table, review_combined_address
from .institution_address_context import (
    is_short_regional_university_name,
    resolve_institution_address_context,
)


COUNTRY_ALIASES = {
    "PEOPLES R CHINA": "China", "PEOPLES R. CHINA": "China", "PEOPLES REP CHINA": "China",
    "PEOPLES REPUBLIC CHINA": "China", "UNITED STATES OF AMERICA": "United States",
    "USA": "United States", "U.S.A.": "United States", "UNITED KINGDOM": "United Kingdom",
    "ENGLAND": "United Kingdom", "SCOTLAND": "United Kingdom", "NORTHERN IRELAND": "United Kingdom",
    "UK": "United Kingdom", "U.K.": "United Kingdom", "WALES": "United Kingdom",
    "NORTH IRELAND": "United Kingdom", "TURKEY": "Republic of Türkiye",
    "TURKIYE": "Republic of Türkiye", "U ARAB EMIRATES": "United Arab Emirates",
    "RUSSIA": "Russia", "RUSSIAN FEDERATION": "Russia", "VATICAN": "Vatican",
    "BOSNIA & HERCEG": "Bosnia and Herzegovina", "BOSNIA & HERCEGOVINA": "Bosnia and Herzegovina",
    "BRUNEI": "Brunei", "DOMINICAN REP": "Dominican Republic", "SOUTH KOREA": "South Korea",
    "KOREA": "South Korea", "REP OF KOREA": "South Korea",
    "CZECH REPUBLIC": "Czechia", "CZECH REP.": "Czechia", "CZECHIA": "Czechia",
}

COUNTRY_CANONICAL_ALIASES = {
    "czech republic": "Czechia",
    "czech rep.": "Czechia",
    "czechia": "Czechia",
    "türkiye": "Republic of Türkiye",
    "turkiye": "Republic of Türkiye",
    "republic of türkiye": "Republic of Türkiye",
    "republic of turkiye": "Republic of Türkiye",
    "korea, republic of": "South Korea",
    "korea republic of": "South Korea",
    "republic of korea": "South Korea",
    "south korea": "South Korea",
    "taiwan": "Taiwan",
    "taiwan, province of china": "Taiwan",
    "taiwan province of china": "Taiwan",
}

INSTITUTION_ALIASES_BACKUP = {
    "California Institute of Technology": ["caltech", "california institute technology"],
    "Chinese Academy of Sciences": ["chinese academy science", "university chinese academy science", "ucas"],
    "University of California System": ["university california"],
    "University of California Berkeley": ["university calif berkeley", "uc berkeley"],
    "University of California Los Angeles": ["ucla"], "University of California Irvine": ["uc irvine"],
    "Johns Hopkins University": ["johns hopkins university", "johns hopkins univ"],
    "Leiden University": ["leiden university", "leiden univ"], "NASA": ["nasa"],
    "NASA Ames Research Center": ["nasa ames research center"], "INAF": ["inaf"],
    "University of Arizona": ["university arizona", "univ arizona"],
    "Cornell University": ["cornell university", "cornell univ"],
    "University Paris Saclay": ["university paris saclay"], "MIT": ["mit"],
    "ETH Zurich": ["eth zurich", "eth zuerich", "eidgenossische technische hochschule zurich"],
    "KU Leuven": ["ku leuven", "katholieke universiteit leuven"],
    "DLR": ["dlr", "german aerospace center", "deutsches zentrum fur luft und raumfahrt"],
    "European Space Agency (ESA)": ["esa", "european space agency"], "CNRS": ["cnrs"],
    "CNR": ["cnr"], "UFMG": ["ufmg", "federal university of minas gerais"],
    "Sternberg Astronomical Institute": ["sternberg astron inst"],
    "Toulouse School of Economics": ["toulouse sch econ"],
    "Institute of Planetology and Astrophysics of Grenoble": ["inst planetol & astrophys grenoble osug a"],
    "American Museum of Natural History": ["american museum natural history"],
    "Natural History Museum": ["natural history museum"],
    "University of Munster": ["westfalische wilhelms universitat"],
    "Academy of Sciences of the Czech Republic": ["academy of sciences cr"],
    "National Autonomous University of Mexico": ["univ nacl autonoma mexico"],
    "European Space Operations Centre": ["esoc", "european space operat ctr esa esoc"],
    "University of La Laguna": ["university la laguna"],
    "Instituto de Astrofísica de Canarias": ["institute astrofis canarias"],
    "Beihang University": ["beihang university"],
    "Center for Astrophysics | Harvard & Smithsonian": ["center astrophys harvard & smithsonian"],
    "Chalmers University of Technology": ["chalmers university technology"],
    "Delft University of Technology": ["delft university technology"],
    "Austrian Academy of Sciences": ["austrian academy science"],
    "Dublin Institute for Advanced Studies": ["dublin institute adv studies"],
    "European Space Astronomy Centre (ESAC)": ["esac campus"],
    "Complutense University of Madrid": ["university complutense madrid"],
    "Carnegie Institution for Science": ["carnegie institute science"],
    "Aristotle University of Thessaloniki": ["aristotle university thessaloniki"],
    "Eötvös Loránd University": ["eotvos lorand university"],
    "European Southern Observatory (ESO)": ["european southern observatory"],
}

ABBREV_REPLACEMENTS = {
    r"\bEngn\b": "Engineering", r"\bSci\b": "Science", r"\bTech\b": "Technology",
    r"\bTechnol\b": "Technology", r"\bTecnol\b": "Tecnologia", r"\bColl\b": "College",
    r"\bAcad\b": "Academy", r"\bInst\b": "Institute", r"\bUniv\b": "University",
    r"\bHosp\b": "Hospital", r"\bDist\b": "District", r"\bGen\b": "General",
    r"\bNatl\b": "National", r"\bPolytech\b": "Polytechnic", r"\bProv\b": "Provincial",
    r"\bDept\b": "Department", r"\bLab\b": "Laboratory", r"\bPolitecn\b": "Politecnico",
    r"\bRes\b": "Research", r"\bFed\b": "Federal", r"\bAerosp\b": "Aerospace",
    r"\bAgcy\b": "Agency", r"\bCtr\b": "Center", r"\bInt\b": "International",
    r"\bEduc\b": "Education", r"\bNacl\b": "Nacional", r"\bNazl\b": "Nazionale",
    r"\bGeofis\b": "Geofisica", r"\bVulcanol\b": "Vulcanologia", r"\bObsv\b": "Observatory",
    r"\bObserv\b": "Observatory", r"\bOperat\b": "Operations", r"\bIst\b": "Istituto",
    r"\bSez\b": "Sezione", r"\bDef\b": "Defense", r"\bGeosci\b": "Geoscience",
    r"\bGeol\b": "Geology", r"\bFis\b": "Fisica", r"\bSch\b": "School",
    r"\bEcon\b": "Economics", r"\bAppl\b": "Applied", r"\bNat\b": "Natural",
    r"\bHist\b": "History", r"\bAssoc\b": "Association", r"\bAstrobiol\b": "Astrobiology",
    r"\bMed\b": "Medicine", r"\bMin\b": "Ministry", r"\bEnvironm\b": "Environmental",
    r"\bAstrofis\b": "Astrofisica",
}

ACRONYM_FIXES = {
    "Nasa": "NASA", "Cnrs": "CNRS", "Esa": "ESA", "Jaxa": "JAXA", "Cnr": "CNR",
    "Csic": "CSIC", "Inaf": "INAF", "Unesp": "UNESP", "Unifesp": "UNIFESP", "Mit": "MIT",
    "Inta": "INTA", "Isas": "ISAS", "Cnes": "CNES", "Ukri": "UKRI", "Stfc": "STFC",
    "Ucl": "UCL", "Eth": "ETH", "Ku": "KU", "Osug": "OSUG", "Ufmg": "UFMG",
    "Ucla": "UCLA", "Dlr": "DLR", "Kfki": "KFKI", "Cicese": "CICESE",
    "Esac": "ESAC", "Eso": "ESO", "Asi": "ASI",
}

MAX_PLANCK_PATTERN = re.compile(r"\bmax[\s‐‑–-]*planck\b", re.I)
# INTA has its own aliases. Keep the existing CAB/explicit-CSIC treatment
# until the joint centre's attribution policy is reviewed.
CSIC_PATTERN = re.compile(r"\b(?:csic|consejo superior de investigaciones|centro de astrobiologia)\b", re.I)
_ABBREVIATIONS = {pattern[2:-2].lower(): (pattern[2:-2], value)
                  for pattern, value in ABBREV_REPLACEMENTS.items()}
_ABBREVIATION_PATTERN = re.compile("|".join(ABBREV_REPLACEMENTS), re.I)

_UNIVERSITY = re.compile(
    r"\b(?:university|universidad|universidade|universitas|universiti|universitat|"
    r"universita|universite|universitet|universitesi|uniwersytet|hochschule|"
    r"yliopisto|egyetem|universitetscentrum|polytechnic|politecnico|penn state)\b", re.I,
)
# An unfamiliar language-specific name can supply positive evidence when
# no other institution is found. It should not outrank an already named unit.
_ADDITIONAL_INSTITUTION_CUE = re.compile(
    r"\b(?:universiteit|universitetet|univerza|universitatsklinikum|universitatsspital)\b", re.I,
)
_INSTITUTION = re.compile(
    r"\b(?:colleges?|institut(?:e|o|et)?|academy|academia|akademie|ecole|school|"
    r"compan(?:y|ies)|cent(?:er|re|ro)|hospital|agency|museum|museo|"
    r"observator(?:y|io|ie)|observatoire|zentrum|minister(?:y|io|o)|"
    r"national\s+(?:[\w-]+\s+){0,3}laboratory|laboratoire|laboratorio|"
    r"systems|government|consejo|consiglio)\b", re.I,
)
_NATIONAL_LABORATORY = re.compile(r"^laborato(?:ry|rio|ire)\s+(?:national|nacional|nationale)\b", re.I)
_ORG_ACRONYM = re.compile(
    r"\b(?:nasa|cnrs|cnr|unifesp|dlr|ucla|ufmg|cicese|kfki|uc irvine|"
    r"eth zurich|ku leuven|esa|esac|esoc|jaxa|caltech|mit|csic|inta|uclouvain|cineca)\b", re.I,
)
_LEGAL_SUFFIX = re.compile(
    r"\b(?:ltd|limited|inc|incorporated|co|corp|corporation|gmbh|llc|s\.?l|s\.?r\.?l|s\.?p\.?a)\.?$", re.I,
)
_ACRONYM_WORD_BOUNDARY = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_STREET_TERM = re.compile(
    r"\b(?:boulevard|street|avenue|blvd|pkwy|hwy|road|rd|drive|dr|suite|floor|"
    r"rue|via|viale|strasse|straße|str|ave|avenida|allee|st)\b", re.I,
)
_STREET_START = re.compile(
    r"^(?:p\.?\s*o\.?\s*box|postfach|case\s+postale|apartado|boulevard|"
    r"rue|avenue|avenida|via|viale|allee|sokak|calle|(?:gpo\s+box|pob)\s+\d+)\b", re.I,
)
# Require an address number for "Way", which also appears in research names
# (for example, Milky Way). A named French square starts with "Place" and
# at least two capitalized name components in the imported address.
_NUMBERED_WAY = re.compile(r"^\d+[a-z]?\s+.+\b(?:way|court)\b", re.I)
_POSTAL_FRAGMENT = re.compile(r"^(?:[\w-]+(?: [\w-]+)+ dr|\d+(?:-\d+){1,2} [a-z]+(?: [a-z]+)?)$", re.I)
_CONSULTANT_ROLE = re.compile(r"^(?:strategic planning|sr cyber secur) consultant$", re.I)
_NAMED_SCHOOL_PARENT = re.compile(r"^(?:tecnol monterrey|cquniv(?:ersity)?(?: australia)?)$", re.I)
_FRENCH_SQUARE = re.compile(r"^(?i:place)(?:\s+[A-Z][\w'’.-]*){2,}$")
_CAMPUS_OR_LOCALITY = re.compile(
    r"^(?:campus|ciudad\s+universit(?:aria|y)|compl(?:esso)?\s+universit(?:ario|y)"
    r")\b|\b(?:mahallesi|mah)\.?$|^(?:college park|university p(?:ark|k)|center valley)$", re.I,
)
# These standalone fragments are only geographic evidence in an affiliation.
# Keep any legacy lookup keys intact, but don't count the address as an institution.
_ADDRESS_ONLY_ALIAS = re.compile(r"^(?:oxford|(?:osawa\s+\d+(?:[-\s]+\d+)*,?\s+)?mitaka)$", re.I)
_UNIT_START = re.compile(
    r"^(?:department|faculty|fac\b|division|div\b|laboratory|group|office|"
    r"departamento|departement|dipartimento|computational\s+physics)\b", re.I,
)
_ACADEMIC_UNIT_ABBREVIATION = re.compile(r"^(?:sch|dept|fac)\.?\s", re.I)
_GENERIC_UNIT = re.compile(
    r"^(?:college|school|faculty|department|chair|division|group)\s+(?:of|for)\b"
    r"|^(?:astrophysics group|astronomy\s*&\s*astrophysics group|international faculty"
    r"|cto office|independent research(?:er)?|independent scholar"
    r"|(?:caac\s+)?senior engineer of aviation meteorology"
    r"|observatory|observatoire|observatorio|technology)$", re.I,
)
_FELLOWSHIP_STATUS = re.compile(r"^(?:[\w–—-]+\s+){0,6}fellow(?:s|ship)?$", re.I)
_FUNDING_SCHEME = re.compile(
    r"^(?:presto|marie\s+(?:sk[lł]odowska[\s‐‑–—-]+)?curie\s+(?:act|actions?)(?:\s+\(msca\))?)$",
    re.I,
)
_ACKNOWLEDGMENT = re.compile(
    r"^(?:(?:this\s+(?:work|research)\s+is\s+)?based\s+on\s+observations?"
    r"|observations?\s+obtained\s+at)\b", re.I,
)
_POSTCODE_START = re.compile(r"^(?:[a-z]{1,3}[- ]?)?\d{4,6}(?:[- ]|$)", re.I)


@dataclass
class ResolutionStats:
    abbreviations: Counter = field(default_factory=Counter)
    aliases: Counter = field(default_factory=Counter)
    complex_patterns: Counter = field(default_factory=Counter)
    unresolved_countries: Counter = field(default_factory=Counter)


def create_lookup_key(text) -> str:
    """Create the article-insensitive lookup key used by the notebook."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\b(of|the|for|and|an|a)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _canonicalize_display_name(name: str) -> str:
    clean = name.strip()
    if clean.islower():
        return clean.upper() if len(clean) <= 4 else clean.title()
    return clean


def _read_json_bytes(uploaded_file) -> tuple[str, bytes]:
    if uploaded_file is None:
        path = Path(__file__).with_name("institutions.json")
        if path.exists():
            return "Bundled Chronotome institutions.json", path.read_bytes()
        return "Embedded backup aliases", json.dumps(
            INSTITUTION_ALIASES_BACKUP, ensure_ascii=False, indent=2
        ).encode("utf-8")
    name = getattr(uploaded_file, "name", "institutions.json")
    if hasattr(uploaded_file, "getvalue"):
        return name, uploaded_file.getvalue()
    return name, uploaded_file.read()


def validate_institution_alias_json(uploaded_file=None) -> dict:
    """Validate a canonical-name → alias-list JSON and return its active lookup."""
    name, content = _read_json_bytes(uploaded_file)
    try:
        data = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"'{name}' is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError("institutions.json must be a non-empty object mapping canonical names to alias lists.")
    invalid = []
    for canonical, aliases in data.items():
        if not isinstance(canonical, str) or not canonical.strip():
            invalid.append(f"Invalid canonical name: {canonical!r}")
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            invalid.append(f"'{canonical}' must map to a list of strings.")
    if invalid:
        raise ValueError("Invalid institutions.json structure. " + " ".join(invalid[:5]))

    flattened: dict[str, str] = {}
    collisions: list[dict] = []
    collision_keys: set[tuple[str, str, str]] = set()

    def safe_put(key: str, canonical: str, origin: str):
        if not key:
            return
        if key in flattened and flattened[key] != canonical:
            conflict = (key, flattened[key], canonical)
            if conflict not in collision_keys:
                collision_keys.add(conflict)
                collisions.append({"Lookup key": key, "Kept canonical": flattened[key],
                                   "Conflicting canonical": canonical, "Origin": origin})
            return
        flattened[key] = canonical

    json_canonicals = set()
    alias_count = 0
    blank_aliases = 0
    explicit_entries = []
    for official_name, aliases in data.items():
        canonical = _canonicalize_display_name(official_name)
        json_canonicals.add(canonical)
        safe_put(create_lookup_key(canonical), canonical, "JSON canonical")
        explicit_entries.append((canonical, canonical, "canonical"))
        for alias in aliases:
            if not alias.strip():
                blank_aliases += 1
                continue
            safe_put(create_lookup_key(alias), canonical, "JSON alias")
            explicit_entries.append((alias, canonical, "alias"))
            alias_count += 1

    # Established literal keys outrank generated keys, even if the literal
    # key appears later in the dictionary. Report any competing names.
    for label, canonical, source in explicit_entries:
        safe_put(create_lookup_key(_normalize_institution(label)), canonical, f"Normalized JSON {source}")

    backup_added = 0
    backup_ignored = []
    for backup_canonical, aliases in INSTITUTION_ALIASES_BACKUP.items():
        backup_key = create_lookup_key(backup_canonical)
        if backup_key not in flattened:
            backup_ignored.append(backup_canonical)
            continue
        true_canonical = flattened[backup_key]
        for alias in aliases:
            keys = dict.fromkeys((create_lookup_key(alias), create_lookup_key(_normalize_institution(alias))))
            for key in keys:
                if key and key not in flattened:
                    backup_added += 1
                safe_put(key, true_canonical, "Backup enrichment")
    return {
        "name": name, "content": content, "data": data, "lookup": flattened,
        "summary": {
            "Alias source": name, "Canonical institutions": len(json_canonicals),
            "JSON aliases": alias_count, "Active lookup entries": len(flattened),
            "Blank aliases ignored": blank_aliases, "Backup aliases added": backup_added,
            "Backup canonicals ignored": len(backup_ignored), "Alias collisions": len(collisions),
        },
        "collisions": pd.DataFrame(collisions),
        "backup_ignored": pd.DataFrame({"Backup canonical ignored": backup_ignored}),
    }


def normalize_diacritics(text: str) -> str:
    if not isinstance(text, str):
        return text
    return "".join(char for char in unicodedata.normalize("NFD", text) if not unicodedata.combining(char))


def remove_random_punctuation(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = re.sub(r"\.\s+(of|the|a|an)\b", r" \1", text, flags=re.I)
    text = re.sub(r"\.+", ".", text)
    text = re.sub(r"\s+\.", ".", text)
    text = re.sub(r"\.(\s+|$)", r"\1", text)
    text = re.sub(r"^\)|\($", "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def apply_abbrev_replacements(text: str, stats: ResolutionStats | None = None) -> str:
    def expand(match: re.Match) -> str:
        abbreviated, replacement = _ABBREVIATIONS[match.group().lower()]
        if stats is not None:
            stats.abbreviations[f"{abbreviated} → {replacement}"] += 1
        return replacement

    return _ABBREVIATION_PATTERN.sub(expand, text)


def _normalize_institution(value: str, stats: ResolutionStats | None = None) -> str:
    normalized = apply_abbrev_replacements(remove_random_punctuation(normalize_diacritics(value)), stats)
    parent, comma, suffix = normalized.rpartition(",")
    # A comma before an incorporated company's legal form is formatting, not
    # an organization boundary. Leave other commas (e.g. campus names) intact.
    if comma and _LEGAL_SUFFIX.fullmatch(suffix.strip()):
        return f"{parent.rstrip()} {suffix.strip()}"
    return normalized


def _institution_alias_key(raw: str, normalized: str, lookup: dict[str, str]) -> str | None:
    # Fused acronyms such as KULeuven are only accepted when this whitespace
    # repair produces an already-known name. Do not infer new aliases.
    for value in (raw, normalized, _ACRONYM_WORD_BOUNDARY.sub(" ", normalized)):
        key = create_lookup_key(value)
        if key in lookup:
            return key
    qualifier = re.fullmatch(r"(.+?)\s*\(([^()]*)\)", normalized)
    if qualifier:
        base, suffix = (create_lookup_key(value) for value in qualifier.groups())
        # A repeated label/acronym is not a campus or unit descriptor. Drop
        # it only when both spellings explicitly identify the same institution.
        if base in lookup and suffix in lookup and lookup[base] == lookup[suffix]:
            return base
    return None


def _institution_override(clean: str) -> tuple[str, str | None] | None:
    """Return a forced canonical label and, where relevant, its audit pattern."""
    lower = clean.lower()
    if re.search(r"\beth\b", lower) and "zurich" in lower:
        return "ETH Zurich", None
    if "ku leuven" in lower or "katholieke universiteit leuven" in lower:
        return "KU Leuven", None
    if "academy of sciences cr" in lower:
        return "Academy of Sciences of the Czech Republic", None
    if re.search(r"\besoc\b|\beuropean space operations\b", lower):
        return "European Space Operations Centre", None
    if MAX_PLANCK_PATTERN.search(lower):
        return "Max Planck Institute", "Max Planck Pattern"
    if CSIC_PATTERN.search(lower):
        return "CSIC", "CSIC Pattern"
    if re.search(r"\bucla\b", lower):
        return "University of California Los Angeles", None
    if re.search(r"\bdlr\b", lower.split(" (", 1)[0]):
        return "DLR", None
    return None


def standardize_institution_name(institution, lookup: dict[str, str], stats: ResolutionStats):
    """Standardize an extracted institution using notebook rules and aliases."""
    if pd.isna(institution) or not str(institution).strip():
        return None
    raw = str(institution)
    clean = _normalize_institution(raw, stats)
    forced = _institution_override(clean)
    if forced is not None:
        canonical, pattern = forced
        if pattern is not None:
            stats.complex_patterns[pattern] += 1
        return canonical
    key = _institution_alias_key(raw, clean, lookup)
    if key is not None:
        canonical = lookup[key]
        stats.aliases[f"{key} → {canonical}"] += 1
        return canonical
    final = re.sub(r"\s{2,}", " ", clean.title()).strip()
    non_acronyms = {"The", "And", "For", "New", "Los", "San", "Via", "Rue", "Des", "Les", "Der",
                    "Und", "Fur", "Univ", "Inst", "Coll", "Dept", "Lab", "Cent", "Sect", "Unit",
                    "Area", "City", "Town", "Park", "Road", "Lane", "Blvd", "Pkwy", "East", "West",
                    "Main", "High"}
    words = []
    for word in final.split():
        plain = re.sub(r"[^\w]", "", word)
        words.append(word.upper() if 3 <= len(plain) <= 4 and word not in non_acronyms else word)
    final = " ".join(words)
    for wrong, right in ACRONYM_FIXES.items():
        final = re.sub(r"\b" + wrong + r"\b", right, final)
    return final or None


def clean_affiliations(affiliation):
    if pd.isna(affiliation):
        return None
    text = str(affiliation).replace("&amp;", "&")
    text = re.sub(r"\[.*?\]", "", text)
    text = remove_random_punctuation(normalize_diacritics(text))
    return re.sub(r"\s*,\s*", ", ", text.strip())


def _affiliation_parts(text: str) -> list[str]:
    """Split addresses on commas, preserving institutional qualifiers in parentheses."""
    if text.count("(") != text.count(")"):
        # Malformed imported text must not swallow the rest of the address.
        return [part.strip() for part in text.split(",") if part.strip()]
    parts = []
    depth = start = 0
    for position, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:position].strip())
            start = position + 1
    parts.append(text[start:].strip())
    return [part for part in parts if part]


def _address_fragment(part: str) -> bool:
    return bool(
        _CAMPUS_OR_LOCALITY.search(part)
        or _STREET_START.search(part)
        or _NUMBERED_WAY.search(part)
        or _FRENCH_SQUARE.fullmatch(part)
        or _POSTCODE_START.search(part)
        or (_STREET_TERM.search(part) and (
            re.search(r"\b\d+\b", part)
            or re.search(r"[- ](?:strasse|straße|street|road|avenue|drive|st|ave|rd)\.?$", part, re.I)
        ))
        or re.fullmatch(r"[\d\s\-]+", part)
    )


def extract_institution_custom(
    affiliation,
    lookup: dict[str, str] | None = None,
    *,
    known_candidates: set[str] | None = None,
):
    """Select one institution; optionally collect explicit dictionary matches for review."""
    if pd.isna(affiliation) or not str(affiliation).strip():
        return None
    parts = _affiliation_parts(str(affiliation))
    if not parts or _ACKNOWLEDGMENT.match(parts[0]):
        return None
    lookup = lookup or {}
    candidates: list[tuple[float, str]] = []
    known_spans: list[tuple[int, int, str]] | None = [] if known_candidates is not None else None
    first_plausible = None
    rejected_locality_alias = False
    unresolved_context_name = False
    for position, part in enumerate(parts):
        normalized = _normalize_institution(part)
        if _ADDRESS_ONLY_ALIAS.fullmatch(normalized):
            rejected_locality_alias = True
            continue
        if (_address_fragment(normalized) or _POSTAL_FRAGMENT.fullmatch(part) or _LEGAL_SUFFIX.fullmatch(normalized)
                or _FUNDING_SCHEME.fullmatch(normalized)):
            continue
        is_contextual, contextual_label = resolve_institution_address_context(part, str(affiliation))
        if is_contextual:
            if contextual_label is None:
                # Do not turn a missing campus into a shared institution node,
                # even if a custom dictionary contains the generic spelling.
                unresolved_context_name = True
            else:
                # Verified VNU-UET / Danang constituent evidence can include
                # a parent name; choose the constituent, not the parent alone.
                score = 64 if is_short_regional_university_name(part) else 24
                candidates.append((score, part))
            continue
        key = _institution_alias_key(part, normalized, lookup)
        known = key is not None
        if not known and _CONSULTANT_ROLE.fullmatch(part):
            continue
        if key is not None and known_spans is not None:
            forced = _institution_override(normalized)
            known_spans.append((position, position + 1, forced[0] if forced else lookup[key]))
        university = _UNIVERSITY.search(normalized)
        national_laboratory = _NATIONAL_LABORATORY.search(normalized)
        institution = _INSTITUTION.search(normalized) or national_laboratory
        additional_cue = _ADDITIONAL_INSTITUTION_CUE.search(normalized)
        acronym = _ORG_ACRONYM.search(normalized)
        company = _LEGAL_SUFFIX.search(normalized)
        max_planck = MAX_PLANCK_PATTERN.search(normalized)
        generic = (
            _GENERIC_UNIT.search(part) or _FELLOWSHIP_STATUS.fullmatch(part)
            or (_UNIT_START.search(normalized) and not national_laboratory)
        )
        if max_planck:
            # A named Max Planck affiliation is preferred even if a generic
            # faculty or a partner university appears in the same address.
            candidates.append((120 + min(len(part), 100) / 100, part))
            continue
        if not generic and (position == 0 or (position == 1 and _CONSULTANT_ROLE.fullmatch(parts[0]))):
            first_plausible = part
        if (known or university or acronym or company
                or ((institution or additional_cue) and not generic)):
            score = (
                (40 if university else 0) + (18 if known else 0)
                + (10 if acronym else 0) + (6 if company else 0)
                + (4 if institution and not university else 0) - (6 if generic else 0)
            )
            # An abbreviated school/department fragment is weaker evidence
            # than a separately named institution. Keep exact unit aliases
            # and the fallback for a standalone unfamiliar name unchanged.
            if not (known or university) and _ACADEMIC_UNIT_ABBREVIATION.match(part):
                score -= 2
            # Don't let a slightly longer spelling outrank an earlier
            # recognized alias of the same kind in a joint affiliation.
            candidates.append((score + (0 if known else min(len(part), 100) / 100), part))

        # Match comma-containing organization names when explicitly listed
        # in the dictionary. Do not combine arbitrary adjacent address fields.
        if lookup:
            for end in range(position + 2, min(position + 4, len(parts) + 1)):
                joined = ", ".join(parts[position:end])
                normalized_joined = _normalize_institution(joined)
                key = _institution_alias_key(joined, normalized_joined, lookup)
                if key is not None and not _ADDRESS_ONLY_ALIAS.fullmatch(normalized_joined):
                    score = 30 + (40 if _UNIVERSITY.search(joined) else 0)
                    candidates.append((score + min(len(joined), 100) / 100, joined))
                    if known_spans is not None and not _address_fragment(normalized_joined):
                        forced = _institution_override(normalized_joined)
                        known_spans.append((position, end, forced[0] if forced else lookup[key]))

    if known_candidates is not None and known_spans:
        # A prefix such as "University of Maryland" is not a second
        # institution when the whole name "University of Maryland, College Park"
        # also matches. Keep longest matches before testing for distinct names.
        next_position = 0
        for start, end, name in sorted(known_spans, key=lambda span: (span[0], -span[1])):
            if start >= next_position:
                known_candidates.add(name)
                next_position = end

    if candidates:
        selected = max(candidates, key=lambda item: item[0])[1]
        if re.match(r"^Sch\.?\s", selected, re.I) and not _institution_alias_key(
            selected, _normalize_institution(selected), lookup
        ):
            parents = [part for part in parts if _NAMED_SCHOOL_PARENT.fullmatch(part)]
            if len(parents) == 1:
                return parents[0]
        return selected
    # Don't replace a rejected locality alias with an unsupported first token
    # (for example, a program acronym with no matched institution in the row).
    if (not rejected_locality_alias and not unresolved_context_name and first_plausible is not None
            and not canonicalize_country_name(first_plausible)):
        return first_plausible
    return None


def _standardize_in_affiliation(raw, affiliation: str, lookup: dict[str, str], stats: ResolutionStats):
    if isinstance(raw, str):
        if _NAMED_SCHOOL_PARENT.fullmatch(raw) and not _institution_alias_key(raw, _normalize_institution(raw), lookup):
            if raw.lower().startswith("cq") and affiliation.lower().endswith(", australia"):
                return "CQUniversity Australia"
            if raw.lower() == "tecnol monterrey" and affiliation.lower().endswith(", mexico"):
                return "Tecnológico de Monterrey"
        contextual, label = resolve_institution_address_context(raw, affiliation)
        if contextual:
            if label is not None:
                stats.complex_patterns["Institution resolved from address context"] += 1
            return label
    return standardize_institution_name(raw, lookup, stats)


def extract_country(affiliation):
    """Preserve recognized country suffixes containing an internal comma."""
    if pd.isna(affiliation) or not str(affiliation).strip():
        return None
    parts = [part.strip() for part in str(affiliation).split(",") if part.strip()]
    if len(parts) < 2:
        return None
    compound_suffix = ", ".join(parts[-2:])
    if compound_suffix.casefold() in COUNTRY_CANONICAL_ALIASES:
        return compound_suffix
    return parts[-1]


def canonicalize_country_name(value, stats: ResolutionStats | None = None):
    """Resolve one country and apply Chronotome's canonical display aliases."""
    if value is None:
        return None
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    candidate = str(value).strip()
    if not candidate:
        return None
    direct = COUNTRY_CANONICAL_ALIASES.get(candidate.casefold())
    if direct:
        return direct
    upper = candidate.upper()
    if upper in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[upper]
    try:
        resolved = pycountry.countries.lookup(candidate).name
    except LookupError:
        cleaned = re.sub(r"[^A-Z ]", "", upper.replace("&", "AND")).strip()
        if cleaned in COUNTRY_ALIASES:
            return COUNTRY_ALIASES[cleaned]
        try:
            resolved = pycountry.countries.lookup(cleaned).name
        except LookupError:
            if stats is not None:
                stats.unresolved_countries[candidate] += 1
            return None
    return COUNTRY_CANONICAL_ALIASES.get(resolved.casefold(), resolved)


def unify_country_alias(raw_string, stats: ResolutionStats):
    if not raw_string:
        return None
    candidate = str(raw_string).upper().strip()
    candidate = re.sub(r"^(?:[A-Z]{2}\s+)+", "", candidate)
    candidate = re.sub(r"\b\d{5}(?:-\d{4})?\b", "", candidate)
    candidate = re.sub(r"[,\-]", " ", candidate)
    candidate = re.sub(r"\s{2,}", " ", candidate).strip()
    return canonicalize_country_name(candidate, stats)


def _counter_table(counter: Counter, item_name: str, limit=None) -> pd.DataFrame:
    rows = counter.most_common(limit)
    return pd.DataFrame(rows, columns=[item_name, "Occurrences"])


def _review_joint_affiliations(
    joint_counts: Counter,
    lookup: dict[str, str],
    joint_affiliation_credits: Mapping[str, Iterable[str]] | None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Validate publication-only credits against exact recognized address evidence."""
    if joint_affiliation_credits is not None and not isinstance(joint_affiliation_credits, Mapping):
        raise ValueError("Joint affiliation credits must map cleaned addresses to institution names.")
    approvals: dict[str, list[str]] = {}
    for address, names in (joint_affiliation_credits or {}).items():
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Joint affiliation credit requires an exact, nonempty cleaned address.")
        if isinstance(names, (str, bytes, Mapping)) or not isinstance(names, Iterable):
            raise ValueError("Joint affiliation credits for an address must be a list of institution names.")
        names = list(names)
        if not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError("Each joint affiliation credit must name one recognized institution.")
        approvals[address] = sorted(set(names))

    audit_rows = []
    credited: dict[str, list[str]] = {}
    for (address, raw, named), count in joint_counts.most_common():
        selected = _standardize_in_affiliation(raw, address, lookup, ResolutionStats())
        eligible = [name for name in named if name != selected]
        extras = approvals.pop(address, [])
        invalid = set(extras) - set(eligible)
        if invalid:
            raise ValueError(
                f"Cannot give additional credit to {', '.join(sorted(invalid))} for this cleaned address. "
                "Choose from the recognized additional institutions in the joint affiliation review."
            )
        if extras:
            credited[address] = extras
        audit_rows.append((address, "; ".join(named), selected, count, eligible, extras))
    if approvals:
        raise ValueError(
            f"No joint affiliation review candidates for cleaned address: {next(iter(approvals))!r}"
        )
    return pd.DataFrame(
        audit_rows,
        columns=[
            "Affiliations_Cleaned", "Known canonical candidates", "Selected institution", "Occurrences",
            "Additional institutions eligible for review", "Additional institutions credited",
        ],
    ), credited


def resolve_entities(
    data: pd.DataFrame,
    alias_json_file=None,
    *,
    joint_affiliation_credits: Mapping[str, Iterable[str]] | None = None,
) -> dict:
    """Resolve entities; reviewed additional credit never supplies network evidence."""
    if "Affiliations" not in data.columns:
        raise ValueError("The dataset is missing the required 'Affiliations' column.")
    if data.empty:
        raise ValueError("The dataset contains no records to resolve.")
    alias_info = validate_institution_alias_json(alias_json_file)
    stats = ResolutionStats()
    articles = data.copy().reset_index(drop=True)
    articles["Article_Index"] = articles.index
    articles["Affiliations_Cleaned"] = articles["Affiliations"].apply(clean_affiliations)
    exploded = articles.assign(
        Affiliations_Cleaned=articles["Affiliations_Cleaned"].fillna("").str.split(";")
    ).explode("Affiliations_Cleaned")
    exploded["Affiliations_Cleaned"] = exploded["Affiliations_Cleaned"].astype(str).str.strip()
    exploded = exploded[exploded["Affiliations_Cleaned"].ne("")].copy()
    lookup = alias_info["lookup"]
    joint_counts: Counter[tuple[str, str | None, tuple[str, ...]]] = Counter()
    combined_findings = {}

    def exact_alias_name(text: str) -> str | None:
        normalized = _normalize_institution(text)
        key = _institution_alias_key(text, normalized, lookup)
        if key is not None:
            override = _institution_override(normalized)
            return override[0] if override else lookup[key]
        return None

    def extract_for_audit(affiliation: str) -> str | None:
        named: set[str] = set()
        institution = extract_institution_custom(affiliation, lookup, known_candidates=named)
        if len(named) > 1:
            joint_counts[(affiliation, institution, tuple(sorted(named)))] += 1
        if named and affiliation not in combined_findings:
            finding = review_combined_address(_affiliation_parts(affiliation), named, alias_name=exact_alias_name)
            if finding is not None:
                combined_findings[affiliation] = finding
        return institution

    exploded["Institution_Raw"] = exploded["Affiliations_Cleaned"].apply(extract_for_audit)
    exploded["Country_Raw"] = exploded["Affiliations_Cleaned"].apply(extract_country)
    exploded["Institution_Extracted"] = [
        _standardize_in_affiliation(raw, address, lookup, stats)
        for raw, address in zip(exploded["Institution_Raw"], exploded["Affiliations_Cleaned"])
    ]
    exploded["Affiliation_Review_Required"] = exploded["Affiliations_Cleaned"].isin(combined_findings)
    combined_review = combined_address_review_table(
        exploded.loc[exploded["Affiliation_Review_Required"]], combined_findings
    )
    multiple_named_institutions, credited_addresses = _review_joint_affiliations(
        joint_counts, lookup, joint_affiliation_credits,
    )
    exploded["Institutions_Credited"] = [
        ([primary] if pd.notna(primary) else []) + credited_addresses.get(address, [])
        for address, primary in zip(exploded["Affiliations_Cleaned"], exploded["Institution_Extracted"])
    ]
    unresolved_institutions = exploded.loc[
        exploded["Institution_Extracted"].isna(), "Affiliations_Cleaned"
    ].value_counts().rename_axis("Unresolved affiliation").reset_index(name="Occurrences")
    exploded["Country_Standardized"] = exploded["Country_Raw"].apply(
        lambda value: unify_country_alias(value, stats)
    )
    keep = [column for column in ["Chronotome_ID", "Article_Index", "Title", "Publication Year", "DOI",
        "Affiliations_Cleaned", "Institution_Raw", "Institution_Extracted", "Institutions_Credited",
        "Affiliation_Review_Required", "Country_Raw", "Country_Standardized"] if column in exploded]
    affiliation_table = exploded[keep].copy().dropna(subset=["Institution_Extracted"])
    countries = exploded.groupby("Article_Index")["Country_Standardized"].apply(
        lambda values: sorted(set(values.dropna()))
    )
    network_institutions = exploded.groupby("Article_Index")["Institution_Extracted"].apply(
        lambda values: sorted(set(values.dropna()))
    )
    publication_institutions = network_institutions
    if credited_addresses:
        publication_institutions = exploded.groupby("Article_Index")["Institutions_Credited"].apply(
            lambda rows: sorted({name for institutions in rows for name in institutions})
        )
    article_summary = data.copy().reset_index(drop=True)
    # Keep the address-table join key when a downstream stage filters or reorders papers.
    article_summary["Article_Index"] = articles["Article_Index"]
    article_summary["Countries_Extracted"] = article_summary.index.to_series().map(countries).apply(
        lambda value: value if isinstance(value, list) else []
    )
    article_summary["Institutions_Extracted"] = article_summary.index.to_series().map(publication_institutions).apply(
        lambda value: list(value) if isinstance(value, list) else []
    )
    article_summary["Institutions_Network_Eligible"] = article_summary.index.to_series().map(network_institutions).apply(
        lambda value: value if isinstance(value, list) else []
    )
    article_summary["Country_Count"] = article_summary["Countries_Extracted"].apply(len)
    article_summary["Collaboration_Type"] = article_summary["Country_Count"].map(
        lambda count: "International" if count > 1 else ("National" if count == 1 else "Undefined")
    )
    article_summary["Country_Classification"] = article_summary["Country_Count"].map(
        lambda count: "MCP" if count > 1 else ("SCP" if count == 1 else "Unknown")
    )
    institution_frequencies = (
        exploded["Institutions_Credited"].explode().value_counts()
        .rename_axis("Institution").reset_index(name="Affiliations")
    )
    summary = pd.DataFrame([
        ("Input articles", len(data)),
        ("Articles with affiliation metadata", int(data["Affiliations"].notna().sum())),
        ("Exploded affiliation rows", len(exploded)),
        ("Affiliations with an extracted institution", int(exploded["Institution_Extracted"].notna().sum())),
        ("Affiliations without an extracted institution", int(unresolved_institutions["Occurrences"].sum())),
        ("Affiliations with multiple known institutions", sum(joint_counts.values())),
        ("Affiliations to check against original author addresses", int(exploded["Affiliation_Review_Required"].sum())),
        ("Affiliations with additional reviewed credit",
         int(exploded["Affiliations_Cleaned"].isin(credited_addresses).sum())),
        ("Affiliations with a standardized country", int(exploded["Country_Standardized"].notna().sum())),
        ("Unique standardized institutions", len(institution_frequencies)),
        ("Unique standardized countries", exploded["Country_Standardized"].nunique(dropna=True)),
        ("International articles", int((article_summary["Collaboration_Type"] == "International").sum())),
        ("National articles", int((article_summary["Collaboration_Type"] == "National").sum())),
        ("Articles with undefined geography", int((article_summary["Collaboration_Type"] == "Undefined").sum())),
    ], columns=["Entity-resolution measure", "Value"])
    return {
        "article_summary": article_summary, "affiliations": affiliation_table,
        "alias_info": alias_info,
        "joint_affiliation_credits": credited_addresses,
        "audit": {
            "summary": summary,
            "abbreviations": _counter_table(stats.abbreviations, "Abbreviation expansion"),
            "aliases": _counter_table(stats.aliases, "Institution alias mapping"),
            "complex_patterns": _counter_table(stats.complex_patterns, "Complex pattern"),
            "unresolved_countries": _counter_table(stats.unresolved_countries, "Unresolved country fragment"),
            "unresolved_institutions": unresolved_institutions,
            "multiple_named_institutions": multiple_named_institutions,
            "combined_affiliation_review": combined_review,
            "institution_frequencies": institution_frequencies,
            "country_frequencies": exploded["Country_Standardized"].value_counts().rename_axis("Country").reset_index(name="Affiliations"),
        },
        "warnings": (
            (["Some affiliation country fragments could not be standardized; review the unresolved-country table."]
             if stats.unresolved_countries else [])
            + (["Some affiliations did not identify an institution."]
               if not unresolved_institutions.empty else [])
        ),
    }
