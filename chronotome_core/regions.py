"""Sourced country and area groupings for regional institutional analysis."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pycountry

from .entity_resolution import canonicalize_country_name

_EU_URL = "https://european-union.europa.eu/principles-countries-history/facts-and-figures-european-union_en"
_OECD_URL = "https://www.oecd.org/en/about/members-partners.html"
_UN_URL = "https://research.un.org/en/unmembers/currentmembers"
_NATO_URL = "https://www.nato.int/en/about-us/organization/nato-member-countries"
_G7_URL = "https://www.elysee.fr/en/G7evian/2026/02/24/what-is-the-g7-1"
_M49_URL = "https://unstats.un.org/unsd/methodology/m49/"


@dataclass(frozen=True)
class RegionPreset:
    countries: tuple[str, ...]
    description: str
    source_url: str


def _iso_codes(codes: str) -> frozenset[str]:
    return frozenset(codes.split())


# ISO alpha-3 codes from the UN Statistics Division's English M49 region table.
# Keep the subregions that are reused by the explicitly defined EMEA/APAC presets.
_AFRICA = _iso_codes("""
    DZA EGY LBY MAR SDN TUN ESH IOT BDI COM DJI ERI ETH ATF KEN MDG MWI MUS MYT MOZ REU RWA SYC
    SOM SSD UGA TZA ZMB ZWE AGO CMR CAF TCD COG COD GNQ GAB STP BWA SWZ LSO NAM ZAF BEN BFA CPV
    CIV GMB GHA GIN GNB LBR MLI MRT NER NGA SHN SEN SLE TGO
""")
_LATIN_AMERICA_CARIBBEAN = _iso_codes("""
    AIA ATG ABW BHS BRB BES VGB CYM CUB CUW DMA DOM GRD GLP HTI JAM MTQ MSR PRI BLM KNA LCA MAF
    VCT SXM TTO TCA VIR BLZ CRI SLV GTM HND MEX NIC PAN ARG BOL BVT BRA CHL COL ECU FLK GUF GUY
    PRY PER SGS SUR URY VEN
""")
_NORTHERN_AMERICA = _iso_codes("BMU CAN GRL SPM USA")
_CENTRAL_ASIA = _iso_codes("KAZ KGZ TJK TKM UZB")
_EASTERN_ASIA = _iso_codes("CHN HKG MAC PRK JPN MNG KOR")
_SOUTH_EASTERN_ASIA = _iso_codes("BRN KHM IDN LAO MYS MMR PHL SGP THA TLS VNM")
_SOUTHERN_ASIA = _iso_codes("AFG BGD BTN IND IRN MDV NPL PAK LKA")
_WESTERN_ASIA = _iso_codes("ARM AZE BHR CYP GEO IRQ ISR JOR KWT LBN OMN QAT SAU PSE SYR TUR ARE YEM")
_EUROPE = _iso_codes("""
    BLR BGR CZE HUN POL MDA ROU RUS SVK UKR ALA DNK EST FRO FIN GGY ISL IRL IMN JEY LVA LTU NOR SJM SWE GBR
    ALB AND BIH HRV GIB GRC VAT ITA MLT MNE MKD PRT SMR SRB SVN ESP AUT BEL FRA DEU LIE LUX MCO NLD CHE
""")
_OCEANIA = _iso_codes("""
    AUS CXR CCK HMD NZL NFK FJI NCL PNG SLB VUT GUM KIR MHL FSM NRU MNP PLW UMI ASM COK PYF NIU PCN
    WSM TKL TON TUV WLF
""")
_AMERICAS = _LATIN_AMERICA_CARIBBEAN | _NORTHERN_AMERICA
_ASIA_M49 = _CENTRAL_ASIA | _EASTERN_ASIA | _SOUTH_EASTERN_ASIA | _SOUTHERN_ASIA | _WESTERN_ASIA

_EU27 = _iso_codes("""
    AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU
    SVK SVN ESP SWE
""")
_OECD = _iso_codes("""
    AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA JPN KOR LVA LTU
    LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA
""")
_NATO = _iso_codes("""
    ALB BEL BGR CAN HRV CZE DNK EST FIN FRA DEU GRC HUN ISL ITA LVA LTU LUX MNE NLD MKD NOR POL
    PRT ROU SVK SVN ESP SWE TUR GBR USA
""")
_G7 = _iso_codes("CAN FRA DEU ITA JPN GBR USA")

# Remove territories and non-member states from the frozen geographic codes to
# match the official 193-member roster. Antarctica is outside these five regions.
_NON_UN_MEMBERS = _iso_codes("""
    ESH IOT ATF MYT REU SHN
    AIA ABW BES VGB CYM CUW GLP MTQ MSR PRI BLM MAF SXM TCA VIR BVT FLK GUF SGS BMU GRL SPM
    HKG MAC PSE
    ALA FRO GGY IMN JEY SJM GIB VAT
    CXR CCK HMD NFK NCL GUM MNP UMI ASM COK PYF NIU PCN TKL WLF
""")
_UN_MEMBERS = (_AFRICA | _AMERICAS | _ASIA_M49 | _EUROPE | _OCEANIA) - _NON_UN_MEMBERS

# Existing affiliation parsing accepts both ISO names and these display labels.
# Use one label for each location when comparing country choices and affiliations.
_ISO_LABELS = {"BRN": "Brunei", "RUS": "Russia", "VAT": "Vatican"}
_REGIONAL_ALIASES = {
    canonicalize_country_name(code): label for code, label in _ISO_LABELS.items()
}


def canonicalize_region_country(value: object) -> str | None:
    """Normalize one affiliation country or country code for regional matching."""
    canonical = canonicalize_country_name(value)
    return None if canonical is None else _REGIONAL_ALIASES.get(canonical, canonical)


def _country_names(codes: Iterable[str]) -> tuple[str, ...]:
    names = set()
    for code in codes:
        country = canonicalize_region_country(code)
        if country is None:
            raise ValueError(f"Unknown ISO alpha-3 country in the regional catalog: {code}")
        names.add(country)
    return tuple(sorted(names, key=str.casefold))


def _preset(codes: Iterable[str], description: str, source: str) -> RegionPreset:
    return RegionPreset(_country_names(codes), description, source)


REGION_PRESETS = {
    "EU-27": _preset(_EU27, "The 27 European Union member states.", _EU_URL),
    "OECD": _preset(_OECD, "OECD member countries; partners and accession candidates are excluded.", _OECD_URL),
    "UN member states": _preset(
        _UN_MEMBERS, "United Nations member states; observer states are excluded.", _UN_URL,
    ),
    "NATO": _preset(_NATO, "NATO member countries; partner countries are excluded.", _NATO_URL),
    "EMEA": _preset(
        _EUROPE | _AFRICA | _WESTERN_ASIA | {"IRN"},
        "Chronotome definition: UN M49 Europe, Africa, and Western Asia, plus Iran. "
        "EMEA has no official membership roster.",
        _M49_URL,
    ),
    "Africa": _preset(_AFRICA, "UN M49 African countries and areas.", _M49_URL),
    "Americas": _preset(_AMERICAS, "UN M49 countries and areas of the Americas.", _M49_URL),
    "Asia": _preset(
        _ASIA_M49 | {"TWN"}, "UN M49 Asian countries and areas, plus Taiwan counted separately.", _M49_URL,
    ),
    "Europe": _preset(_EUROPE, "UN M49 European countries and areas.", _M49_URL),
    "Oceania": _preset(_OCEANIA, "UN M49 Oceanian countries and areas.", _M49_URL),
    "Asia-Pacific (APAC)": _preset(
        (_EASTERN_ASIA | _SOUTH_EASTERN_ASIA | _SOUTHERN_ASIA | _OCEANIA | {"TWN"}) - {"IRN"},
        "Chronotome definition: UN M49 Eastern, South-eastern, and Southern Asia and Oceania. "
        "Taiwan is counted separately; Iran is excluded as it belongs to the EMEA preset.",
        _M49_URL,
    ),
    "Northern America": _preset(
        _NORTHERN_AMERICA, "UN M49 Northern America; Mexico is classified under Central America.", _M49_URL,
    ),
    "Latin America and the Caribbean": _preset(
        _LATIN_AMERICA_CARIBBEAN, "UN M49 Latin America and the Caribbean, including Mexico.", _M49_URL,
    ),
    "G7": _preset(_G7, "The seven G7 countries; the European Union participates as a bloc.", _G7_URL),
}

COUNTRY_OPTIONS = _country_names(country.alpha_3 for country in pycountry.countries)
