"""Reopen the prepared dataset in a Chronotome ingestion ZIP, without extracting files.

The descriptor checks for accidental edits, not authorship. Even members that
match their advertised SHA-256 must pass the local schema and relationship checks.
Only the selected tables are read. Workbooks, past outputs and executable objects
are never loaded or copied into a resumed workflow.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import stat
import struct
import zipfile
import zlib

import numpy as np
import pandas as pd

from .export import dataframe_csv, dataframe_excel
from .linked_tables import _COLUMNS, _DETAILS, _KEYS
from .metadata_coverage import _FIELDS, _FUSED, coverage_exports
from .preprocessing import DATABASE_ORDER, FINAL_COLUMNS, normalize_title_key
from .readiness import dataset_readiness, limitations


_MAIN = "processed_data"
_DETAIL_TABLE = "publication_details"
_SCHEMA = {
    _MAIN: ["Chronotome_ID", *FINAL_COLUMNS],
    **{name: [*_KEYS, *fields] for name, fields in _COLUMNS.items()},
    _DETAIL_TABLE: [*_KEYS, *_DETAILS, "Linked Reference Count"],
}
_MIB = 1024 * 1024
_BAD_CHAR = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]")


def _path(name):
    return "merged_bibliometric_dataset.csv" if name == _MAIN else f"linked_tables/{name}.csv"


def project_descriptor(final, linked_tables, metadata, config, *, csv_exports=None) -> bytes:
    """Describe the snapshot using the CSV bytes already prepared by ingestion."""
    tables = {}
    for name, frame in {_MAIN: final, **linked_tables}.items():
        entry = {"rows": len(frame), "columns": list(frame.columns)}
        if not frame.empty:
            data = csv_exports[_path(name)] if csv_exports is not None else dataframe_csv(frame)
            entry["sha256"] = hashlib.sha256(data).hexdigest()
        tables[name] = entry
    descriptor = {
        "format": "Chronotome ingestion", "version": 1, "tables": tables,
        "metadata": metadata, "config": config,
        # A present, empty reference export and a missing field are both blank CSV cells.
        "empty_references": np.packbits(
            final["Cited References Raw"].eq("").fillna(False).to_numpy(dtype=bool)
        ).tobytes().hex(),
    }
    return json.dumps(descriptor, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _archive(content):
    # Our writer creates a single-disk archive without a ZIP comment. Bound
    # directory size before ZipFile constructs one object for each member.
    if not isinstance(content, bytes) or not 22 <= len(content) <= 256 * _MIB:
        raise ValueError("Provide the original ingestion ZIP, up to 256 MiB.")
    marker, disk, first, count, total, size, offset, comment = struct.unpack_from("<4s4H2LH", content, -22)
    if (marker != b"PK\x05\x06" or disk or first or comment or count != total or total > 512
            or size > _MIB or offset + size != len(content) - 22):
        raise ValueError("Invalid or oversized project ZIP directory.")
    return zipfile.ZipFile(io.BytesIO(content))


def _check_members(archive):
    seen = set()
    expanded = 0
    for item in archive.infolist():
        name = item.orig_filename
        expanded += item.file_size
        allowed = name in {"metadata_coverage.png", "metadata_coverage.svg", "metadata_coverage.pdf"} or (
            re.fullmatch(r"(?:additional_fields/|linked_tables/)?[\w-]+\.(?:json|csv|txt|xlsx)", name)
        )
        if (not allowed
                or name != item.filename or name.casefold() in seen or len(seen) >= 512
                or item.flag_bits & 1 or stat.S_ISLNK(item.external_attr >> 16)
                or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or item.file_size > 256 * _MIB or expanded > 1024 * _MIB):
            raise ValueError("Unsafe, duplicate or oversized member in project ZIP.")
        seen.add(name.casefold())
    if "project.json" not in archive.namelist() or archive.getinfo("project.json").file_size > 2 * _MIB:
        raise ValueError("Expected project.json in a Chronotome ingestion ZIP.")


def _unique_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate project descriptor key.")
    return result


def _descriptor(archive):
    doc = json.loads(archive.read("project.json").decode(), object_pairs_hook=_unique_pairs)
    if (not isinstance(doc, dict) or doc.get("format") != "Chronotome ingestion"
            or type(doc.get("version")) is not int or doc["version"] != 1
            or not isinstance(doc.get("metadata"), dict) or not isinstance(doc.get("config"), dict)
            or not isinstance(doc.get("tables"), dict)):
        raise ValueError("Unsupported Chronotome project format or version.")
    config = doc["config"]
    year = config.get("collection_year")
    if (set(config) != {"enable_time_filter", "collection_year"}
            or type(config["enable_time_filter"]) is not bool
            or year is not None and (type(year) is not int or not 1 <= year <= 9999)):
        raise ValueError("Invalid project ingestion settings.")
    tables = doc["tables"]
    if not (set(_SCHEMA) - {_DETAIL_TABLE, "source_metadata"} <= set(tables) <= set(_SCHEMA)):
        raise ValueError("Unexpected project table schema.")
    cells = 0
    files = set()
    for name, spec in tables.items():
        if not isinstance(spec, dict):
            raise ValueError("Invalid project table descriptor.")
        rows, columns = spec.get("rows"), spec.get("columns")
        if (type(rows) is not int or rows < 0 or not isinstance(columns, list)
                or not all(isinstance(s, str) for s in columns) or len(set(columns)) != len(columns)):
            raise ValueError("Invalid project table dimensions.")
        if name == _DETAIL_TABLE:
            valid = columns[:len(_KEYS)] == list(_KEYS) and set(columns) <= set(_SCHEMA[name])
        else:
            valid = columns == _SCHEMA[name]
        if not valid:
            raise ValueError(f"Unexpected columns for {name}.")
        cells += rows * len(columns)
        if rows:
            files.add(_path(name))
    if cells > 20_000_000 or not tables[_MAIN]["rows"]:
        raise ValueError("Empty or oversized project dataset.")
    names = set(archive.namelist())
    if not files <= names or any(n.startswith("linked_tables/") and n not in files for n in names):
        raise ValueError("Project tables are missing or unexpected.")
    counts = {name: spec["rows"] for name, spec in tables.items() if name != _MAIN}
    if doc["metadata"].get("linked_table_counts") != counts:
        raise ValueError("Project metadata does not match the linked tables.")
    return doc


def _table(archive, name, spec):
    columns = spec["columns"]
    if not spec["rows"]:
        return pd.DataFrame(columns=columns)
    path = _path(name)
    with archive.open(path) as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != spec.get("sha256"):
            raise ValueError(f"Project data changed: {path}.")
    # Use a strict row parser: no inferred index, guessed missing tokens,
    # duplicate-header renaming or silent row padding.
    values = {key: [] for key in columns}
    with archive.open(path) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        def lines():
            # A row packed with delimiters must not allocate millions of cells
            # before the width check below gets a chance to run.
            while line := stream.readline(_MIB + 1):
                if len(line) > _MIB or _BAD_CHAR.search(line):
                    raise ValueError(f"Oversized or invalid text line in {path}.")
                yield line

        reader = csv.reader(lines(), strict=True)
        if next(reader, None) != columns:
            raise ValueError(f"Incorrect project CSV header: {path}.")
        count = 0
        for count, row in enumerate(reader, 1):
            if count > spec["rows"] or len(row) != len(columns):
                raise ValueError(f"Incorrect project CSV dimensions: {path}.")
            for dest, cell in zip(values.values(), row):
                dest.append(cell or None)
    if count != spec["rows"]:
        raise ValueError(f"Incorrect project CSV row count: {path}.")
    frame = pd.DataFrame(values, dtype=object)
    del values
    _restore_types(frame, name)
    return frame


def _restore_types(frame, name):
    integers = {"Source row", "Position", "Affiliation ID", "Author position", "Year",
                "Publication Year", "Cited Reference Count", "Linked Reference Count"}
    numbers = integers | {"Cited by", "FWCI", "Field Citation Ratio", "Relative Citation Ratio",
                          "Altmetric Score", "Score"}
    for key in numbers.intersection(frame):
        numeric = pd.to_numeric(frame[key], errors="raise")
        valid = numeric.dropna()
        if (not np.isfinite(valid).all() or (valid < 0).any()
                or key in integers and (valid.mod(1).ne(0).any() or (valid >= 2**63).any())
                or key in {"Publication Year", "Year"} and not valid.between(1, 9999).all()):
            raise ValueError(f"Invalid numeric project field: {key}.")
        if key == "Publication Year":
            frame[key] = numeric.astype(float)
        elif key in integers:
            frame[key] = numeric.astype("Int64")
        else:
            frame[key] = numeric.astype("Float64" if name == _MAIN else float)
    for key in {"Collective", "Corresponding"}.intersection(frame):
        if not frame[key].dropna().isin(["True", "False"]).all():
            raise ValueError(f"Invalid author field: {key}.")
        frame[key] = frame[key].map({"True": True, "False": False}).astype("boolean")
    if name in _COLUMNS and len(frame) > 500:
        for key in {"File ID", "Database", "Vocabulary", "Identifier type"}.intersection(frame):
            frame[key] = frame[key].astype("category")


def _restore_papers(frame, empty):
    if not isinstance(empty, str) or len(empty) != 2 * ((len(frame) + 7) // 8) or not re.fullmatch("[0-9a-f]+", empty):
        raise ValueError("Invalid empty-reference metadata.")
    blank = np.unpackbits(np.frombuffer(bytes.fromhex(empty), dtype=np.uint8))[:len(frame)].astype(bool)
    if frame.loc[blank, "Cited References Raw"].notna().any():
        raise ValueError("Invalid empty-reference metadata.")
    frame.loc[blank, "Cited References Raw"] = ""
    for key in ("Databases", "Source Files"):
        def decode(value):
            items = json.loads(value or "null")
            if (not isinstance(items, list) or not items or len(items) > 512
                    or not all(isinstance(i, str) and i.strip() and not _BAD_CHAR.search(i) for i in items)
                    or len({i.casefold() for i in items}) != len(items)
                    or key == "Databases" and not set(items) <= set(DATABASE_ORDER)
                    or key == "Source Files" and any("/" in i or "\\" in i or i in {".", ".."} for i in items)):
                raise ValueError(f"Invalid project {key}.")
            return items
        frame[key] = frame[key].map(decode)
    if not frame["Chronotome_ID"].is_unique:
        raise ValueError("Duplicate publication identities.")
    for uid, doi, title, year, primary, sources in frame[[
        "Chronotome_ID", "DOI", "Title", "Publication Year", "Primary Database", "Databases"
    ]].itertuples(index=False, name=None):
        if not re.fullmatch(r"CT-[0-9a-f]{32}", uid or "") or primary not in sources:
            raise ValueError("Invalid publication identity or primary database.")
        identity = None
        if doi:
            identity = "doi:" + doi
        elif pd.notna(year) and pd.notna(label := normalize_title_key(title)):
            identity = f"title-year:{label}|{int(year)}"
        if identity and uid != "CT-" + hashlib.sha256(identity.encode()).hexdigest()[:32]:
            raise ValueError("Publication identity does not match the DOI or title and year.")
    frame["DOI"] = frame["DOI"].astype("string")


def _check_links(frame, linked, metadata):
    papers = dict(zip(frame["Chronotome_ID"], zip(frame["Databases"], frame["Source Files"])))
    origins = {}
    files = {}
    provenance = linked["provenance"]
    for uid, file_id, row, db, filename, collection, *_ in provenance.itertuples(index=False, name=None):
        if (uid not in papers or not re.fullmatch(r"FILE_\d{4,}", file_id or "")
                or pd.isna(row) or row < 1 or (file_id, row) in origins
                or db not in papers[uid][0] or not filename
                or filename.casefold() not in {f.casefold() for f in papers[uid][1]}
                or files.setdefault(file_id, (db, filename)) != (db, filename)
                or collection != metadata.get("collection")):
            raise ValueError("Invalid or orphaned project provenance.")
        origins[file_id, row] = uid
    if set(origins.values()) != papers.keys():
        raise ValueError("Missing publication provenance.")
    for name, table in linked.items():
        if name == "provenance":
            continue
        for uid, file_id, row in zip(*(table[key] for key in _KEYS)):
            if not uid or origins.get((file_id, row)) != uid:
                raise ValueError(f"Orphaned project row in {name}.")
    sources = linked.get("source_metadata")
    if sources is not None and (len(sources) != len(origins) or sources.duplicated(["File ID", "Source row"]).any()):
        raise ValueError("Source metadata does not match the project sources.")
    citations = linked["citation_observations"]
    if (len(citations) != len(origins) or citations.duplicated(["File ID", "Source row"]).any()
            or any(files[f][0] != db for f, db in zip(citations["File ID"], citations["Database"]))):
        raise ValueError("Citation observations do not match the project sources.")
    bridges = linked["author_affiliations"]
    if not bridges.empty:
        for name, column, target in (("authors", "Position", "Author position"),
                                     ("affiliations", "Affiliation ID", "Affiliation ID")):
            table = linked[name]
            keys = ("File ID", "Source row")
            valid = set(zip(*(table[key] for key in (*keys, column))))
            if bridges[target].isna().any() or any(
                row not in valid for row in zip(*(bridges[key] for key in (*keys, target)))
            ):
                raise ValueError("Orphaned author–affiliation link.")


def _restore_coverage(metadata, frame, provenance):
    """Source observations cannot be re-created from the fused fields alone."""
    if "coverage_percentages" not in metadata and "coverage_records" not in metadata:
        return pd.DataFrame()
    values, records = metadata.get("coverage_percentages"), metadata.get("coverage_records")
    if not isinstance(values, dict) or not isinstance(records, dict):
        raise ValueError("Invalid metadata coverage descriptor.")
    labels = [source for source in DATABASE_ORDER if source in records] + [_FUSED]
    sizes = provenance["Database"].value_counts().to_dict()
    sizes[_FUSED] = len(frame)
    if (set(records) != set(labels) or not set(sizes) <= set(labels)
            or any(type(n) is not int or n != sizes.get(name, 0) for name, n in records.items())
            or values.get("columns") != labels or values.get("index") != list(_FIELDS)):
        raise ValueError("Unexpected metadata coverage labels or source counts.")
    data = values.get("data")
    if not isinstance(data, list) or len(data) != len(_FIELDS):
        raise ValueError("Invalid metadata coverage dimensions.")
    for row in data:
        if not isinstance(row, list) or len(row) != len(labels):
            raise ValueError("Invalid metadata coverage dimensions.")
        for label, value in zip(labels, row):
            if value is not None and (not records[label] or type(value) not in (int, float) or not 0 <= value <= 100):
                raise ValueError("Invalid metadata coverage percentage.")
    table = pd.DataFrame(data, columns=labels, index=pd.Index(_FIELDS, name="Field"), dtype=float)
    table.attrs["records"] = records
    return table


def open_project(content: bytes) -> dict:
    """Restore a prepared ingestion result for run_chronotome(ingestion_result=...)."""
    try:
        with _archive(content) as archive:
            _check_members(archive)
            doc = _descriptor(archive)
            tables = {name: _table(archive, name, spec) for name, spec in doc["tables"].items()}
        frame = tables.pop(_MAIN)
        _restore_papers(frame, doc.get("empty_references"))
        _check_links(frame, tables, doc["metadata"])
        coverage = _restore_coverage(doc["metadata"], frame, tables["provenance"])
    except (zipfile.BadZipFile, zlib.error, csv.Error, EOFError, RecursionError, OverflowError,
            NotImplementedError, struct.error) as exc:
        raise ValueError("Unreadable Chronotome project archive or table.") from exc
    exports = {_path(name): dataframe_csv(data)
               for name, data in {_MAIN: frame, **tables}.items() if not data.empty}
    readiness = dataset_readiness(frame, tables)
    doc["metadata"]["readiness"] = readiness.to_dict("records")
    exports["dataset_readiness.csv"] = dataframe_csv(readiness)
    exports["dataset_readiness.xlsx"] = dataframe_excel(readiness, "Dataset readiness")
    if not coverage.empty:
        exports.update(coverage_exports(coverage))
    exports["project.json"] = project_descriptor(
        frame, tables, doc["metadata"], doc["config"], csv_exports=exports,
    )
    return {
        "processed_data": frame, "linked_tables": tables, "metadata": doc["metadata"],
        "readiness": readiness, "metadata_coverage": coverage, "limitations": limitations(readiness),
        "config": doc["config"], "warnings": [], "exports": exports,
    }
