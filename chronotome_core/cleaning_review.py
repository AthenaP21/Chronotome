"""Review and apply exact-entry edits to a resolved corpus."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd


CLEANING_FIELDS = {
    "Author": ("Author Full Names", "Authors"),
    "Institution": ("Institutions_Extracted",),
    "Keyword": ("Author Keywords", "Keywords Plus", "Scopus Indexed Keywords"),
}
_MISSING_TERMS = {"", "na", "n/a", "nan", "none", "null", "<na>"}
_AUDIT_COLUMNS = ["Field", "Original", "Replacement", "Affected articles"]


def _key(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@dataclass(frozen=True)
class CleaningDecision:
    """Replace one full entry with the reviewed display value."""

    kind: str
    original: str
    replacement: str

    def __post_init__(self) -> None:
        if self.kind not in CLEANING_FIELDS:
            raise ValueError("Choose an author, institution, or keyword mapping.")
        for field in ("original", "replacement"):
            value = getattr(self, field)
            if not isinstance(value, str) or _key(value) in _MISSING_TERMS:
                raise ValueError("Enter an original value and a replacement.")
            value = " ".join(value.split()) if not any(char in value for char in ";\t\r\n\x00") else ""
            if not value or (field == "replacement" and value.startswith(("=", "+", "-", "@"))):
                raise ValueError("Enter a single name or keyword without separators or spreadsheet formulas.")
            object.__setattr__(self, field, value)
        if self.original == self.replacement:
            raise ValueError("The new value must differ from the current value.")


def _entries(value: object) -> list[str]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    if isinstance(value, str):
        return [item.strip() for item in value.split(";") if item.strip()]
    return []


def find_cleaning_values(
    articles: pd.DataFrame, kind: str, query: str, *, limit: int = 20,
) -> tuple[list[str], bool]:
    """Find a bounded set of existing values by partial search."""
    query_key = _key(query)
    if kind not in CLEANING_FIELDS or len(query_key) < 2:
        return [], False
    found: dict[str, str] = {}
    for column in CLEANING_FIELDS[kind]:
        if column not in articles:
            continue
        for value in articles[column].array:
            for entry in _entries(value):
                key = _key(entry)
                if query_key in key and key not in found and key not in _MISSING_TERMS:
                    if len(found) == limit:
                        return sorted(found.values(), key=str.casefold), True
                    found[key] = entry
    return sorted(found.values(), key=str.casefold), False


def _replace_entry(value: object, original_key: str, target_key: str, target: str):
    entries = _entries(value)
    keys = [_key(item) for item in entries]
    matched_original = original_key in keys
    if not matched_original and target_key not in keys:
        return value, False
    replacements = []
    emitted_target = False
    for item, key in zip(entries, keys):
        if key in (original_key, target_key):
            if not emitted_target:
                replacements.append(target)
                emitted_target = True
        else:
            replacements.append(item)
    if replacements == entries:
        return value, matched_original
    rewritten = replacements if isinstance(value, list) else "; ".join(replacements)
    return rewritten, matched_original


def _review_edit(
    articles: pd.DataFrame,
    decision: CleaningDecision,
    *,
    apply: bool,
    sample_limit: int = 0,
    decision_rows: list | None = None,
) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    result = articles.copy(deep=False) if apply else articles
    original_key = _key(decision.original)
    target_key = _key(decision.replacement)
    affected = bytearray(len(articles))
    samples: dict[int, dict] = {}
    matched_original = False
    for column in CLEANING_FIELDS[decision.kind]:
        if column not in articles:
            continue
        values = articles[column]
        changed_values = None
        for position, value in enumerate(values.array):
            replacement, matched = _replace_entry(value, original_key, target_key, decision.replacement)
            matched_original |= matched
            if replacement is value:
                continue
            affected[position] = 1
            if apply:
                if changed_values is None:
                    changed_values = list(values.array)
                changed_values[position] = replacement
            elif len(samples) < sample_limit or position in samples:
                if position not in samples:
                    samples[position] = {
                        name: articles[name].iat[position] for name in ("Title", "Publication Year", "DOI")
                        if name in articles
                    }
                    samples[position]["Before"] = ""
                    samples[position]["After"] = ""
                row = samples[position]
                for label, entry in (("Before", value), ("After", replacement)):
                    note = f"{column}: {'; '.join(_entries(entry))}"
                    row[label] = f"{row[label]}\n{note}".strip()
        if changed_values is not None:
            result[column] = pd.Series(changed_values, index=articles.index, dtype=values.dtype)
    if not matched_original:
        return articles, 0, pd.DataFrame()
    if decision_rows is not None and "Chronotome_ID" in articles:
        decision_rows.extend(
            (paper_id, decision.kind, decision.original, decision.replacement)
            for paper_id, changed in zip(articles["Chronotome_ID"], affected) if changed
        )
    return result, sum(affected), pd.DataFrame(samples.values())


def preview_cleaning_decision(
    articles: pd.DataFrame,
    decision: CleaningDecision,
    *,
    limit: int = 12,
) -> tuple[int, pd.DataFrame]:
    """Count affected articles and show a bounded sample without changing data."""
    _, count, samples = _review_edit(articles, decision, apply=False, sample_limit=limit)
    return count, samples


def apply_cleaning_decisions(
    resolved: dict,
    decisions: Iterable[CleaningDecision],
) -> dict:
    """Replay reviewed edits on the stage output, preserving source metadata."""
    articles = resolved["article_summary"]
    affiliations = resolved["affiliations"]
    audit = resolved["audit"]
    affected_institutions = False
    journal = []
    decision_rows = []
    for decision in decisions:
        if not isinstance(decision, CleaningDecision):
            raise ValueError("Cleaning edits must be CleaningDecision values.")
        articles, count, _ = _review_edit(articles, decision, apply=True, decision_rows=decision_rows)
        if count == 0:
            raise ValueError(f"No article values would change for {decision.original!r}.")
        if decision.kind == "Institution":
            affected_institutions = True
            affiliations = affiliations.copy(deep=False)
            original_key, target_key = _key(decision.original), _key(decision.replacement)
            names = affiliations["Institution_Extracted"]
            keys = names.map(_key)
            selected = keys.isin((original_key, target_key))
            affiliations["Institution_Extracted"] = names.mask(selected, decision.replacement)
            # Renaming a credit must rename any independent evidence for that
            # credit, but must not promote a credit-only match into the graph.
            for frame, column in (
                (articles, "Institutions_Network_Eligible"),
                (affiliations, "Institutions_Credited"),
            ):
                if column in frame:
                    frame[column] = frame[column].map(
                        lambda value: _replace_entry(
                            value, original_key, target_key, decision.replacement,
                        )[0]
                    )
        journal.append((decision.kind, decision.original, decision.replacement, count))
    if affected_institutions:
        summary = audit["summary"].copy()
        credited = affiliations.get("Institutions_Credited", affiliations["Institution_Extracted"]).explode()
        summary.loc[
            summary["Entity-resolution measure"].eq("Unique standardized institutions"), "Value"
        ] = credited.nunique()
        audit = {
            **audit,
            "summary": summary,
            "institution_frequencies": credited.value_counts().rename_axis("Institution")
                .reset_index(name="Affiliations"),
        }
    return {
        **resolved, "article_summary": articles, "affiliations": affiliations, "audit": audit,
        "cleaning_decisions": pd.DataFrame(journal, columns=_AUDIT_COLUMNS),
        "publication_decisions": pd.DataFrame(
            decision_rows, columns=["Chronotome_ID", "Field", "Original", "Replacement"]
        ),
    }


def serialize_cleaning_decisions(decisions: pd.DataFrame) -> bytes:
    """Write active decisions in replay order with their affected article counts."""
    return json.dumps(decisions.to_dict("records"), ensure_ascii=False, indent=2).encode("utf-8")
