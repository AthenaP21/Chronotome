"""Flag source addresses whose author-to-institution boundaries need review."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Set

import pandas as pd

from .preprocessing import select_author_text


# For an incomplete comma boundary, require a registered, unusually distinctive
# acronym and a second institution-like name; ordinary department/parent,
# street, and city segments do not trigger this heuristic.
_POSSIBLE_JOIN = re.compile(
    r"^(?P<acronym>[A-Z][A-Z0-9]{4,15})\s+"
    r"(?P<rest>(?i:institut(?:e|o)?|universit(?:y|as|at|e|a|ad|ade|eit|et)?)"
    r"\s+[\w-]+(?:\s+[\w-]+)+)"
)
_INDEPENDENT_NAME = re.compile(
    r"^(?:inst(?:itut(?:e|o)?)?|univ(?:ersit(?:y|as|at|e|a|ad|ade|eit|et)?)?)"
    r"\s+[^\W\d_][\w-]*(?:\s+[^\W\d_][\w-]*){1,5}$",
    re.IGNORECASE,
)

AddressReviewFinding = tuple[str, tuple[str, ...], str]


def review_combined_address(
    parts: list[str],
    known_candidates: Set[str],
    *,
    alias_name: Callable[[str], str | None],
) -> AddressReviewFinding | None:
    """Return audit evidence, without adding any publication or network candidates.

    Full recognized institution matches come from the normal parser. The extra
    phrase check can flag a likely missing separator, but not assert a second
    author's affiliation or warrant an address split.
    """
    if not known_candidates:
        return None

    for part in parts:
        incomplete = _POSSIBLE_JOIN.fullmatch(part)
        if incomplete is None:
            continue
        prefix = alias_name(incomplete["acronym"])
        if not prefix or alias_name(part) or not any(name != prefix for name in known_candidates):
            continue
        return (
            "Possible missing separator between institution names",
            tuple(sorted(known_candidates | {prefix})),
            part,
        )

    if len(known_candidates) >= 3:
        return "At least three recognized institutions in one address", tuple(sorted(known_candidates)), ""
    if len(known_candidates) == 2:
        for part in parts:
            if _INDEPENDENT_NAME.fullmatch(part) and not alias_name(part):
                return (
                    "Two recognized institutions plus an institute-like fragment",
                    tuple(sorted(known_candidates)),
                    part,
                )
    return None


def combined_address_review_table(
    flagged: pd.DataFrame, findings: Mapping[str, AddressReviewFinding],
) -> pd.DataFrame:
    """Keep per-paper evidence, including author brackets lost during cleaning."""
    columns = ["Article_Index", "Chronotome_ID", "Title", "Publication Year", "DOI",
               "Affiliations_Cleaned", "Institution_Raw", "Institution_Extracted", "Affiliations"]
    review = flagged.reindex(columns=columns).reset_index(drop=True)
    review.insert(3, "Authors", select_author_text(flagged).array)
    review.rename(columns={"Affiliations": "Original affiliations",
                           "Institution_Extracted": "Selected institution"}, inplace=True)
    evidence = [findings[address] for address in review["Affiliations_Cleaned"]]
    review["Review reason"] = [reason for reason, _, _ in evidence]
    review["Recognized institution names"] = ["; ".join(names) for _, names, _ in evidence]
    review["Possible combined fragment"] = [fragment for _, _, fragment in evidence]
    return review
