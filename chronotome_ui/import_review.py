"""Shared file-first import review for guided ingestion and Full workflow."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from chronotome_core.dimensions import has_dimensions_pair, validate_dimensions_pair
from chronotome_core.runner import inspect_duplicates
from chronotome_core.import_review import (
    DATABASES, MAPPING_FIELDS, inspect_imports, mapping_template,
    read_mapping_template, review_imports, suggest_mapping,
)
from chronotome_ui.state import upload_signature


_EXTRA = "Additional field"


def _digest(value):
    # Mapping order matters when two columns supply the same field.
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


@dataclass
class ReviewedImport:
    uploads: list
    decisions: dict
    collection: str
    signature: tuple
    combine_dimensions: bool = False

    def plan(self) -> dict:
        """Read full records only on submission. Never ingest the preview sample."""
        return review_imports(inspect_imports(self.uploads), self.decisions, self.collection,
                              combine_dimensions=self.combine_dimensions)

    def duplicate_preview(self, prefix, plan=None):
        """Cache only candidate papers, never the full uploads or the complete corpus."""
        cache = f"_{prefix}_duplicate_preview"
        identity = f"{prefix}-duplicates-{_digest(self.signature)}"
        previous, review = st.session_state.get(cache, (None, None))
        if previous != identity:
            if previous:
                st.session_state.pop(f"{previous}-decisions", None)
            st.session_state.pop(cache, None)
            review = None
            if plan is not None and len({item["database"] for item in plan["selected"]}) > 1:
                review = inspect_duplicates(plan)
                st.session_state[cache] = identity, review
        return identity, review


def _preview(uploads):
    inspection = inspect_imports(uploads)
    # Streamlit already holds the uploads. Keep only a small independent sample
    # for mapping edits, not full raw frames or views of their backing arrays.
    for item in inspection["files"]:
        item["frame"] = item["frame"].head(20).copy()
    return inspection


def _database_label(name):
    return {"WoS": "Web of Science", "Custom": "Custom / unknown"}.get(name, name)


def _field_mapping(item, database, key):
    frame = item["frame"]
    mapping = item["mapping"]
    if database != item["database"] and not (database == "Custom" and item["status"] == "Generic"):
        mapping = suggest_mapping(frame, item["format"], database)
    editing = st.toggle(
        "Edit fields or apply a mapping template", value=database == "Custom" or "Title" not in mapping.values(),
        key=f"{key}-edit",
    )
    if editing:
        template = st.file_uploader("Mapping template (optional)", type="json", key=f"{key}-template")
        if template is not None:
            try:
                mapping = read_mapping_template(template.getvalue(), frame.columns)
            except ValueError as exc:
                st.error(str(exc))
                return None

    samples = []
    for field in frame:
        values = frame[field].dropna()
        samples.append(str(values.iloc[0])[:120] if not values.empty else "")
    table = pd.DataFrame({
        "Original column": frame.columns,
        "Chronotome field": [mapping.get(field, _EXTRA) for field in frame],
        "Sample": samples,
    })
    st.caption("This mapping covers the publication table. Additional fields are kept in the source exports. "
               "Recognized identifiers, classifications and other source details are linked by Chronotome_ID.")
    if editing:
        st.caption("Select a Chronotome field in the middle column. A title field is required.")
        edited = st.data_editor(
            table, hide_index=True, width="stretch", disabled=["Original column", "Sample"],
            column_config={"Chronotome field": st.column_config.SelectboxColumn(
                options=[_EXTRA, *MAPPING_FIELDS], required=True, width="medium",
            )}, key=f"{key}-map-{_digest(mapping)}",
        )
        targets = dict(zip(frame, edited["Chronotome field"]))
        mapping = {field: targets[field] for field in dict.fromkeys([*mapping, *frame])
                   if targets[field] != _EXTRA}
    else:
        st.dataframe(table, hide_index=True, width="stretch")

    if "Title" not in mapping.values():
        st.warning("Choose the column that contains publication titles.")
        return None
    st.download_button(
        "Download mapping template", mapping_template(mapping), f"{item['id']}_mapping.json",
        "application/json", key=f"{key}-download",
    )
    return mapping


def _file_decision(item, key, multiple):
    needs_source = item["status"] in {"Ambiguous", "Generic"}
    if multiple:
        st.text(f"{item['id']}  ·  {item['name']}")
    for warning in item["warnings"]:
        st.text(warning)
    if item["status"] == "Invalid":
        return {"include": False}
    if multiple:
        include, source, group, order = st.columns([1, 2, 2, 1])
        if not include.checkbox("Include", value=item["include"], key=f"{key}-include"):
            return {"include": False}
    else:
        source, group = st.columns(2)

    detected = item["database"]
    database = source.selectbox(
        "Database", DATABASES, index=None if needs_source else DATABASES.index(detected),
        placeholder="Choose a database", format_func=_database_label, key=f"{key}-source",
    )
    collection = group.text_input("Collection", item["collection"], key=f"{key}-collection").strip()
    position = order.number_input("Order", min_value=1, value=item["order"], key=f"{key}-order") if multiple else 1
    decision = {"include": True, "collection": collection, "order": position}
    if database != detected or needs_source:
        decision["database"] = database

    with st.expander("Detection evidence and field mapping", expanded=needs_source or database == "Custom"):
        for reason in item["evidence"]:
            st.text(reason)
        if item["query"]:
            st.text(f"Search query: {item['query']}")
        if item["coverage"]:
            st.caption("Detected coverage · " + " · ".join(
                f"{field}: {value}" for field, value in item["coverage"].items()
            ))
        if database is None:
            st.warning("Choose the source above or select Custom / unknown to map this file.")
            return None
        mapping = _field_mapping(item, database, f"{key}-{database}")
        if mapping is None:
            return None
        if database != detected or list(mapping.items()) != list(item["mapping"].items()):
            decision["mapping"] = mapping
    return decision


def render_import_review(prefix: str) -> ReviewedImport | None:
    st.caption("Upload one or more files, including split exports. You can keep your own filenames.")
    uploads = st.file_uploader(
        "Bibliographic files", accept_multiple_files=True, key=f"{prefix}-files",
        help="CSV, tab-delimited text, Excel, Scopus plain text, WoS tagged text, MEDLINE, RIS, BibTeX, PubMed XML or OpenAlex JSON.",
    )
    signature = upload_signature(uploads)
    cache_key = f"_{prefix}_inspection"
    if st.session_state.get(cache_key, (None,))[0] != signature:
        st.session_state.pop(cache_key, None)
    if st.button("Inspect uploaded files", type="primary", disabled=not uploads, key=f"{prefix}-inspect"):
        with st.spinner("Checking file structure, fields and publication identifiers…"):
            st.session_state[cache_key] = signature, _preview(uploads)
    if cache_key not in st.session_state:
        return None

    _, inspection = st.session_state[cache_key]
    items = inspection["files"]
    multiple = len(items) > 1
    st.markdown("## 2. Review detected sources" if prefix == "ingestion" else "### Review detected sources")
    overview = pd.DataFrame([{
        "File ID": item["id"], "File": item["name"], "Database": _database_label(item["database"]),
        "Format": item["format"], "Profile": item["profile"], "Records": item["records"],
        "Detection": item["status"], "Years": item["coverage"].get("Years", ""),
    } for item in items])
    st.dataframe(overview, hide_index=True, width="stretch")
    for warning in inspection["warnings"]:
        st.text(warning)
    if not inspection["overlaps"].empty:
        with st.expander("File overlap and duplicate copies", expanded=True):
            st.caption("Based on detected fields. The final report uses your reviewed mappings. "
                       "Overlap is the share of distinct identifiers found in both files, "
                       "out of all identifiers of that type in either file.")
            st.dataframe(inspection["overlaps"], hide_index=True, width="stretch")
    if multiple:
        st.caption("Give files from the same search the same collection name. Use different names to keep "
                   "searches separate. Order sets which record takes priority when citation counts tie.")
    key = f"{prefix}-{_digest(signature)}"
    decisions = {
        item["id"]: _file_decision(item, f"{key}-{item['id']}", multiple) for item in items
    }
    if any(value is None for value in decisions.values()):
        return None
    included = [decision for decision in decisions.values() if decision["include"]]
    if not included:
        st.warning("Include at least one valid file to continue.")
        return None
    collections = list(dict.fromkeys(d["collection"] for d in included))
    if "" in collections:
        st.warning("Give each included file a collection name.")
        return None
    collection = collections[0]
    if len(collections) > 1:
        collection = st.selectbox("Collection to analyze", collections, key=f"{key}-active",
                                  help="Only this collection will be harmonized.")
    if not multiple and included[0] == {key: items[0][key] for key in ("include", "collection", "order")}:
        decisions = {}  # No manual choices for this single export.
    try:
        plan = review_imports(inspection, decisions, collection)
        combine_dimensions = False
        if has_dimensions_pair(plan["selected"]):
            combine_dimensions = st.radio(
                "Dimensions exports",
                ["Combine by Publication ID", "Import independently"],
                key=f"{key}-dimensions-{_digest(collection)}", horizontal=True,
            ) == "Combine by Publication ID"
            if combine_dimensions:
                st.caption("Keep the full record and fill missing fields from its bibliometric mapping "
                           "record. Unmatched papers are kept. Each ID must be unique within its profile.")
                validate_dimensions_pair(plan["selected"])
            else:
                st.caption("Import both profiles as separate records. Standard DOI and title-year "
                           "deduplication still applies.")
    except ValueError as exc:
        st.error(str(exc))
        return None
    choices = _digest([decisions, collection, combine_dimensions])
    if len(included) > 1 and not st.checkbox(
        "I confirm the selected files, collections and order.", key=f"{key}-confirm-{choices}",
    ):
        return None
    return ReviewedImport(uploads, decisions, collection, (signature, choices), combine_dimensions)
