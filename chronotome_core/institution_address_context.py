"""Conservative location rules for names shared by several institutions."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


_GENERIC_NIT = r"(?:national|natl) (?:institute|inst) (?:of )?technol(?:ogy)?"
_GENERIC_NIT_NAME = re.compile(rf"{_GENERIC_NIT}(?: nit)?")
_EXPLICIT_NIT_NAME = re.compile(rf"(?:{_GENERIC_NIT}|nit) (.+)")
_SEPARATORS = re.compile(r"[\s.\-–—]+")
_POSTAL_CODE = re.compile(r"(?<!\d)\d{6}(?!\d)")
_OTHER_ORGANIZATION = re.compile(
    r"\b(?:university|univ|college|coll|polytechnic|academy|acad)\b"
)
_GENERIC_NUST_NAME = re.compile(
    r"(?:national|natl) (?:university|univ) (?:of )?(?:sciences?|sci)(?: and | *& *)technol(?:ogy)?(?: nust)?"
)
_NUST_COUNTRY = re.compile(r"(?:^| )(pakistan|romania)$")
_NUST_LOCALITY = re.compile(
    r"(?:\d{5,6} )?(islamabad|karachi|rawalpindi|bucharest|bucuresti)(?: \d{5,6})?"
)
_PNEC_NAME = re.compile(r"(?:nust campus )?(?:pakistan navy|pn) (?:engn|engineering) (?:coll|college)")
_MCS_NAME = re.compile(r"(?:nust campus )?(?:mil|military) (?:coll|college) (?:of )?signals")
_POLITEHNICA_NAME = re.compile(r"politehn(?:ica)? (?:bucharest|bucuresti)")
_POLITEHNICA_STREET = re.compile(
    r"(?:313 splaiul independentei|splaiul independentei (?:(?:nr|no) )?313)"
)
_SHORT_UET_NAME = re.compile(
    r"univ(?:ersity)? (?:of )?(?:engineering|engn)(?: and | *& *)technol(?:ogy)?(?: uet)?"
)
_SHORT_UST_NAME = re.compile(
    r"univ(?:ersity)? (?:of )?(?:sciences?|sci)(?: and | *& *)technol(?:ogy)?"
)
_REGIONAL_COUNTRY = re.compile(r"(?:^| )(pakistan|viet ?nam|yemen|south korea|republic of korea)$")
_ADDRESS_NUMBER = re.compile(r"(?<!\S)\d{4,7}(?!\S)")
_VNU_HANOI = re.compile(r"vnu|viet ?nam (?:national|natl) univ(?:ersity)?")
_DA_NANG_PARENT = re.compile(r"(?:the )?univ(?:ersity)? (?:of )?da ?nang")
_SANA_A_PROGRAM = re.compile(
    r"(?:fac|faculty) (?:of )?(?:comp|computer|computing) (?:&|and) (?:it|information technology)"
    r"|(?:dept|department) (?:of )?(?:biomed|biomedical) (?:engn|engineering)"
)
_ADEN_PROGRAM = re.compile(r"(?:informat|information) (?:technol|technology) (?:dept|department)")
_DAEJEON_PROGRAM = re.compile(r"ict (?:informat|information) (?:secur|security) (?:engn|engineering)")
_OTHER_LAHORE_UNIT = re.compile(r"\b(?:rcet|rachna college|kala shah kaku|ksk)\b")


@dataclass(frozen=True)
class _RegionalUniversity:
    country: str
    places: tuple[str, ...]
    label: str
    regions: tuple[str, ...] = ()
    postcodes: tuple[str, ...] = ()
    required_marker: re.Pattern[str] | None = None
    blocked_marker: re.Pattern[str] | None = None

    def locality(self, fragment: str) -> bool:
        words = _without_address_number(fragment)
        return words in self.places or words in {
            f"{place} {region}" for place in self.places for region in self.regions
        }


_UET_RULES = (
    # Official Lahore and KSK contacts: civil.uet.edu.pk, coe.uet.edu.pk.
    # Without a named campus label, don't infer a separate campus from the PIN.
    _RegionalUniversity("pakistan", ("lahore",), "University of Engineering and Technology Lahore",
                        ("punjab",), ("54000", "54890", "39161"), blocked_marker=_OTHER_LAHORE_UNIT),
    # Official campus: uettaxila.edu.pk/ContactUs/; city code: Pakistan Post.
    _RegionalUniversity("pakistan", ("taxila",), "University of Engineering and Technology Taxila",
                        ("punjab",), ("47050", "47080")),
    # Official university: uetpeshawar.edu.pk/contact-us/; both codes are city-compatible.
    _RegionalUniversity("pakistan", ("peshawar",), "University of Engineering and Technology Peshawar",
                        ("khyber pakhtunkhwa", "kpk"), ("25000", "25120")),
    # uet.vnu.edu.vn/en/address/. VNU is necessary to distinguish it from HUST.
    _RegionalUniversity("vietnam", ("hanoi", "ha noi"), "VNU University of Engineering and Technology",
                        required_marker=_VNU_HANOI),
)
_UST_RULES = (
    # ustb.edu.pk/about.php
    _RegionalUniversity("pakistan", ("bannu",), "University of Science and Technology Bannu",
                        ("khyber pakhtunkhwa", "kpk")),
    # Preserve the named University of Danang constituent, not the parent alone.
    # en.dut.udn.vn/contact-us-22.html
    _RegionalUniversity("vietnam", ("danang", "da nang"),
                        "The University of Danang – University of Science and Technology",
                        required_marker=_DA_NANG_PARENT),
    # UST's admission guide identifies the information-security program at ETRI.
    _RegionalUniversity("south korea", ("daejeon",), "Korea University of Science and Technology",
                        required_marker=_DAEJEON_PROGRAM),
    # Distinguish the two cities without making any historical merger assumption.
    # Sana'a faculties: ust.edu.ye; Aden address and IT faculty: ust.edu.
    _RegionalUniversity("yemen", ("sanaa", "sana a"), "University of Science and Technology, Sana'a",
                        required_marker=_SANA_A_PROGRAM),
    _RegionalUniversity("yemen", ("aden",), "University of Science and Technology, Aden",
                        required_marker=_ADEN_PROGRAM),
)
_OTHER_REGIONAL_CITIES = frozenset({
    "islamabad", "karachi", "rawalpindi", "mardan", "gujranwala", "kala shah kaku", "bucharest",
    "ho chi minh city", "seoul", "busan",
})


@dataclass(frozen=True)
class _Campus:
    label: str
    places: tuple[str, ...]
    regions: tuple[str, ...]
    pin: str | None
    require_region: bool = False
    require_pin: bool = False

    def locality(self, fragment: str) -> bool:
        # A city mentioned in a department, street, or another organization
        # name is not a locality. Require a whole postal-style fragment.
        words = _POSTAL_CODE.sub("", fragment)
        words = " ".join(words.split())
        return words in self.places or words in {
            f"{place} {region}" for place in self.places for region in self.regions
        }

    def continuation(self, fragment: str) -> bool:
        words = _POSTAL_CODE.sub("", fragment)
        words = " ".join(words.split())
        return self.locality(fragment) or words in ("", "pin", "pin code", *self.regions)

    def supported_by(self, tail: list[str], pins: set[str]) -> bool:
        if pins and pins != {self.pin}:
            return False
        if self.require_pin and not pins:
            return False
        if self.require_region and not any(
            _without_address_number(part) in self.regions
            or any(_without_address_number(part) == f"{place} {region}"
                   for place in self.places for region in self.regions)
            for part in tail
        ):
            return False
        return all(self.continuation(part) for part in tail)


# The postal reference comes from each institution's own contact page.
_CAMPUSES = (
    # https://nitrr.ac.in/contact.php
    _Campus(
        "National Institute of Technology Raipur",
        ("raipur",),
        ("chhattisgarh", "chhatisgarh", "cg"),
        "492010",
    ),
    # https://www.nitt.edu/home/contact/
    _Campus(
        "National Institute of Technology Tiruchirappalli",
        ("tiruchirappalli", "tiruchirapalli", "thiruchirappalli", "trichy", "tiruchy"),
        ("tamil nadu",),
        "620015",
    ),
    # https://www.nitrkl.ac.in/Institute/ContactUs/
    _Campus("National Institute of Technology Rourkela", ("rourkela",), ("odisha", "orissa"), "769008"),
    # https://www.nits.ac.in/contact-us
    _Campus("National Institute of Technology Silchar", ("silchar",), ("assam", "cachar"), "788010"),
)
_BY_PLACE = {place: campus for campus in _CAMPUSES for place in campus.places}

# For the following campuses explicit spellings are handled by the alias file.
# These rules apply only to a generic name with independent address evidence.
# A missing PIN in the rule means we have not verified one; do not ignore
# a supplied number. Srinagar is shared by two different institutes.
_ADDRESS_CAMPUSES = _CAMPUSES + (
    _Campus("National Institute of Technology Kurukshetra", ("kurukshetra",), ("haryana",), "136119"),
    _Campus("National Institute of Technology Patna", ("patna",), ("bihar",), "800005"),
    _Campus("National Institute of Technology Warangal", ("warangal",), ("telangana",), "506004", require_region=True),
    _Campus("National Institute of Technology Warangal", ("hanamkonda",), ("telangana",), "506004", require_pin=True),
    _Campus("National Institute of Technology Hamirpur", ("hamirpur",),
            ("himachal pradesh", "himachal prades", "hp"), None, require_region=True),
    _Campus("National Institute of Technology Durgapur", ("durgapur",), ("west bengal",), None),
    _Campus("National Institute of Technology Karnataka", ("surathkal", "mangalore", "mangaluru"),
            ("karnataka",), "575025", require_region=True),
    _Campus("National Institute of Technology Srinagar", ("srinagar", "hazratbal srinagar"),
            ("j&k", "jammu & kashmir", "jammu and kashmir"), "190006", require_region=True),
    _Campus("National Institute of Technology Uttarakhand", ("srinagar",), ("uttarakhand",),
            "246174", require_region=True, require_pin=True),
    _Campus("National Institute of Technology Jamshedpur", ("jamshedpur",), ("jharkhand",), "831014"),
    _Campus("National Institute of Technology Puducherry", ("karaikal",), ("puducherry", "pondicherry"),
            "609609", require_region=True),
    _Campus("National Institute of Technology Nagaland", ("dimapur",), ("nagaland",), "797103", require_region=True),
    _Campus("National Institute of Technology Manipur", ("imphal",), ("manipur",), "795004", require_region=True),
    _Campus("National Institute of Technology Arunachal Pradesh", ("jote",),
            ("arunachal pradesh", "arunachal prade"), None, require_region=True),
    _Campus("National Institute of Technology Agartala", ("agartala",), ("tripura",), "799046", require_region=True),
    _Campus("National Institute of Technology Sikkim", ("ravangla",), ("sikkim",), "737139", require_region=True),
    _Campus("National Institute of Technology Mizoram", ("chaltlang",), ("mizoram",), "796012", require_region=True),
    _Campus("National Institute of Technology Andhra Pradesh", ("tadepalligudem",),
            ("andhra pradesh",), "534101", require_region=True),
    _Campus("National Institute of Technology Meghalaya", ("shillong",), ("meghalaya",), None, require_region=True),
)
_NIT_REGIONS = frozenset(region for campus in _ADDRESS_CAMPUSES for region in campus.regions)


def _words(text: str) -> str:
    return _SEPARATORS.sub(" ", text.casefold()).strip()


def _without_address_number(fragment: str) -> str:
    return " ".join(_ADDRESS_NUMBER.sub("", fragment).split())


def _regional_rules(name: str) -> tuple[_RegionalUniversity, ...]:
    if _SHORT_UET_NAME.fullmatch(name):
        return _UET_RULES
    if _SHORT_UST_NAME.fullmatch(name):
        return _UST_RULES
    return ()


def is_short_regional_university_name(name: str) -> bool:
    """Identify just the two generic names governed by city/parent rules."""
    return bool(_regional_rules(_words(name)))


def _regional_university_from_address(
    affiliation: str, generic_name: str, rules: tuple[_RegionalUniversity, ...],
) -> str | None:
    if ";" in affiliation:
        return None
    address = "".join(
        char for char in unicodedata.normalize("NFD", affiliation)
        if not unicodedata.combining(char) and char not in "'’"
    )
    parts = [_words(part) for part in address.split(",") if part.strip()]
    if not parts or (country := _REGIONAL_COUNTRY.search(parts[-1])) is None:
        return None
    country_name = {"viet nam": "vietnam", "republic of korea": "south korea"}.get(country[1], country[1])
    parts[-1] = parts[-1][:country.start()].strip()
    if any(_REGIONAL_COUNTRY.fullmatch(part) for part in parts):
        return None

    # Localities must occupy their own address fragment. A city in the name
    # of a department, employer, or street is not locality evidence.
    all_rules = (*_UET_RULES, *_UST_RULES)
    if any(_without_address_number(part) in _OTHER_REGIONAL_CITIES for part in parts):
        return None
    possible = [rule for rule in all_rules if any(rule.locality(part) for part in parts)]
    if len(possible) != 1 or possible[0] not in rules or possible[0].country != country_name:
        return None
    rule = possible[0]
    required_marker = rule.required_marker
    if required_marker is not None and not any(required_marker.fullmatch(part) for part in parts):
        return None
    if rule.blocked_marker is not None and any(rule.blocked_marker.search(part) for part in parts):
        return None
    if any(_OTHER_ORGANIZATION.search(part) and part != generic_name
           and not (required_marker is not None and required_marker.fullmatch(part))
           for part in parts):
        return None
    start = next(index for index, part in enumerate(parts) if rule.locality(part))
    tail = parts[start:]
    if any(not rule.locality(part) and _without_address_number(part) not in ("", *rule.regions)
           for part in tail):
        return None
    if rule.postcodes and any(
        code not in rule.postcodes for part in tail for code in _ADDRESS_NUMBER.findall(part)
    ):
        return None
    return rule.label


def _named_campus(name: str) -> _Campus | None:
    named = _EXPLICIT_NIT_NAME.fullmatch(name)
    return _BY_PLACE.get(named[1]) if named else None


def _nust_from_address(affiliation: str) -> str | None:
    """Disambiguate the Pakistan/Romania NUST names from one address."""
    if ";" in affiliation:
        return None
    ascii_address = "".join(
        char for char in unicodedata.normalize("NFD", affiliation) if not unicodedata.combining(char)
    )
    parts = [_words(part) for part in ascii_address.split(",") if part.strip()]
    if not parts or (country := _NUST_COUNTRY.search(parts[-1])) is None:
        return None
    parts[-1] = parts[-1][:country.start()]
    if any(_NUST_COUNTRY.search(part) for part in parts):
        return None

    localities = [
        (index, match[1]) for index, part in enumerate(parts)
        if (match := _NUST_LOCALITY.fullmatch(part))
    ]
    if not localities:
        return None
    tail = parts[localities[-1][0] + 1:]
    allowed_tail = {"", "islamabad capital territory"} if country[1] == "pakistan" else {"", "sector 6"}
    if any(part not in allowed_tail and not _POSTAL_CODE.fullmatch(part) and not re.fullmatch(r"\d{5}", part)
           for part in tail):
        return None
    cities = {city for _, city in localities}
    pnec = any(_PNEC_NAME.fullmatch(part) for part in parts)
    mcs = any(_MCS_NAME.fullmatch(part) for part in parts)
    politehnica = any(_POLITEHNICA_NAME.fullmatch(part) or _POLITEHNICA_SHORT.fullmatch(part) for part in parts)
    street = any(_POLITEHNICA_STREET.fullmatch(part) for part in parts)
    # The generic name itself and corroborating named units must not trip the
    # competing-organization guard. Unrelated institutions in the same address
    # are not positive evidence for the ambiguous name.
    markers = (_GENERIC_NUST_NAME, _PNEC_NAME, _MCS_NAME, _POLITEHNICA_NAME, _POLITEHNICA_SHORT)
    if any(_OTHER_ORGANIZATION.search(part) and not any(marker.fullmatch(part) for marker in markers)
           for part in parts):
        return None

    if country[1] == "pakistan":
        # https://nust.edu.pk/about-us/, https://pnec.nust.edu.pk/contact/,
        # https://mcs.nust.edu.pk/contact/
        if politehnica or street or (pnec and mcs):
            return None
        if (
            (cities == {"islamabad"} and not pnec)
            or (cities == {"karachi"} and pnec)
            or (cities == {"rawalpindi"} and mcs)
        ):
            return "National University of Sciences and Technology (NUST)"
    else:
        # https://upb.ro/contact/: 313 Splaiul Independenței, 060042 Bucharest.
        has_postcode = any("060042" in _POSTAL_CODE.findall(part) for part in parts)
        if cities and cities <= {"bucharest", "bucuresti"} and not (pnec or mcs):
            if politehnica or (street and has_postcode):
                return "National University of Science and Technology POLITEHNICA Bucharest"
    return None


_POLITEHNICA_SHORT = re.compile(r"natl univ sci & technol politehn")

# Do not turn a shared institution name into one worldwide network node.
# A place must be a postal fragment, not a word in a lab or colleague's name.
_SHARED_NAMES = {
    "asia univ": "Asia University",
    "asia university": "Asia University",
    "univ georgia": "University of Georgia",
    "university of georgia": "University of Georgia",
    "china med univ": "China Medical University",
    "china medical university": "China Medical University",
}
_LOCATIONS = {
    "Asia University": (
        ("Taiwan", r"taichuang|taichung", r"taiwan"),
        ("Japan", r"tokyo|musashino", r"japan"),
    ),
    "University of Georgia": (
        ("United States", r"athens", r"(?:(?:ga|georgia) )?(?:usa|united states)"),
        ("Georgia", r"(?:ge \d+ )?tbilisi", r"georgia"),
    ),
    "China Medical University": (
        ("Taiwan", r"taichung|tainan", r"taiwan"),
        ("China", r"shenyang", r"china|peoples r china|people's republic of china"),
    ),
}


def _shared_name(name: str, affiliation: str) -> str | None:
    if ";" in affiliation:
        return None
    affiliation = re.sub(r"\btaiwan,\s*province of china\s*$", "Taiwan", affiliation, flags=re.I)
    parts = [re.sub(r" \d{3}$", "", _without_address_number(_words(part))) for part in affiliation.split(",")]
    matches = [
        (country, ending) for country, city, ending in _LOCATIONS[name]
        if any(re.fullmatch(city, part) for part in parts[:-1])
    ]
    if len(matches) == 1 and re.fullmatch(matches[0][1], parts[-1]):
        return f"{name} ({matches[0][0]})"
    return None


def resolve_institution_address_context(
    name: str | None, affiliation: str,
) -> tuple[bool, str | None]:
    """Return whether to handle this name and, if safe, the campus to credit.

    A handled name with no campus must not become a generic institution or a
    global alias. No country is imputed or written by this helper.
    """
    normalized = _words(name) if name else ""
    if normalized in _SHARED_NAMES:
        return True, _shared_name(_SHARED_NAMES[normalized], affiliation)
    if normalized in {"uam", "ism"}:
        address = _words(affiliation)
        if (normalized == "uam" and address.endswith(", poland") and "poznan" in address
                and re.search(r"\badam mickiewi(?:e)?cz\b", address)):
            return True, None
        if (normalized == "ism" and address.endswith(", france") and "marseille" in address
                and "inst movement sci" in address):
            return True, None
    if _POLITEHNICA_SHORT.fullmatch(normalized):
        return True, _nust_from_address(affiliation)
    if regional_rules := _regional_rules(normalized):
        return True, _regional_university_from_address(affiliation, normalized, regional_rules)
    if _GENERIC_NUST_NAME.fullmatch(normalized):
        label = _nust_from_address(affiliation)
        # If the full name explicitly includes its acronym, preserve that raw
        # identity rather than promoting a lab or school on a conflicting campus.
        if label is None and normalized.endswith(" nust"):
            return False, None
        return True, label
    named = _named_campus(normalized)
    generic = _GENERIC_NIT_NAME.fullmatch(normalized) is not None or (
        normalized == "nit" and _words(affiliation).endswith(" india")
    )
    if not generic and named is None:
        return False, None
    if ";" in affiliation:
        return True, None

    fragments = [_words(part) for part in affiliation.split(",") if part.strip()]
    has_india = bool(fragments) and (
        fragments[-1] == "india" or fragments[-1].endswith(" india")
    )
    if has_india:
        fragments[-1] = fragments[-1].removesuffix("india").strip()
        if not fragments[-1]:
            fragments.pop()
    localities = [
        (i, campus) for i, part in enumerate(fragments) for campus in _ADDRESS_CAMPUSES
        if campus.locality(part)
    ]
    named_in_address = {campus for part in fragments if (campus := _named_campus(part))}
    supported = {campus for _, campus in localities} | named_in_address
    if named is not None:
        # A campus explicitly written in the institution name is not inferred
        # from a possibly stale administrative region. Do not select one
        # campus if the address also identifies a different supported campus.
        return True, named.label if not supported - {named} else None

    # For a generic name, require an Indian address and one independently
    # present campus locality. Never infer a campus from PIN or state alone.
    if not has_india or not localities:
        return True, None
    start = localities[0][0]
    if any(_OTHER_ORGANIZATION.search(part) or (
        part != normalized and _EXPLICIT_NIT_NAME.fullmatch(part)
    ) for part in fragments[:start]):
        return True, None
    # A state and PIN can precede the city ("Pondicherry 609609, Karaikal").
    while start and _without_address_number(fragments[start - 1]) in _NIT_REGIONS:
        start -= 1
    pins = set(_ADDRESS_NUMBER.findall(" ".join(fragments)))
    matches = {
        campus.label for _, campus in localities
        if not named_in_address - {campus} and campus.supported_by(fragments[start:], pins)
    }
    return True, next(iter(matches)) if len(matches) == 1 else None
