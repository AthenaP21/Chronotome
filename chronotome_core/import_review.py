"""Inspect raw uploads once and review grouping, source and field choices before fusion."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd

from .dimensions import validate_dimensions_pair
from .import_profiles import MAPPING_FIELDS, _key, detect_profile, record_identifiers, suggest_mapping
from .io import (
    INTERNAL_SOURCE_FILE_COLUMN, InputError, LoadedFile, _attach_source_filename,
    _bytes, _read_upload_content, normalize_doi,
)
from .preprocessing import DATABASE_DISPLAY_NAMES, publication_years


DATABASES = tuple(DATABASE_DISPLAY_NAMES)


def _validate_mapping(mapping, columns):
    if not isinstance(mapping, dict) or not all(
        isinstance(key, str) and key in columns and value in MAPPING_FIELDS for key, value in mapping.items()
    ):
        raise InputError("The mapping must use existing source columns and allowed publication fields.")
    if "Title" not in mapping.values():
        raise InputError("Map a column to Title before continuing.")
    return dict(mapping)


def mapping_template(mapping: dict[str, str]) -> bytes:
    """Save column assignments, never data samples or uploaded names."""
    _validate_mapping(mapping, mapping)
    return json.dumps({"version": 1, "mapping": mapping}, ensure_ascii=False, indent=2).encode()


def read_mapping_template(content: bytes, columns) -> dict[str, str]:
    if len(content) > 256_000:
        raise InputError("Mapping template exceeds 256 KB.")

    def unique_keys(items):
        if len(dict(items)) != len(items):
            raise InputError("Duplicate column name in mapping template.")
        return dict(items)

    try:
        data = json.loads(content, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        raise InputError("Choose a valid Chronotome JSON mapping template.") from exc
    if not isinstance(data, dict) or set(data) != {"mapping", "version"} or data["version"] != 1:
        raise InputError("Unrecognized mapping template version or fields.")
    return _validate_mapping(data["mapping"], set(columns))


def _text(value):
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFC", str(value)).strip()


def _fields(frame, mapping, target):
    """First present value of the aliases mapped to one publication field."""
    result = pd.Series(pd.NA, index=frame.index, dtype=object)
    for col, field in mapping.items():
        if field == target:
            result = result.where(result.notna(), frame[col])
    return result


def _coverage(frame, mapping):
    counts = {}
    for target in ("DOI", "Abstract", "Affiliations", "Cited References Raw"):
        values = _fields(frame, mapping, target)
        if target == "DOI":
            values = values.map(normalize_doi)
        count = values.astype("string").str.strip().ne("").sum()
        counts[target] = f"{count / len(frame):.1%}"
    years = publication_years(_fields(frame, mapping, "Publication Year")).dropna()
    counts["Years"] = f"{int(years.min())}–{int(years.max())}" if len(years) else "—"
    return counts


def _identifiers(frame, mapping):
    """Keep identifier namespaces separate; only compare like with like."""
    result = defaultdict(set)
    for db, col, key in record_identifiers(frame, frame.attrs["format"]):
        if mapping.get(col) != "Keywords Plus":
            result["EID" if db == "Scopus" else db].add(key)
    for col in frame:
        label = col.strip().casefold()
        if mapping.get(col) == "DOI":
            result["DOI"].update(frame[col].map(normalize_doi).dropna())
        elif label in {"pmid", "pmcid"}:
            for item in frame[col].dropna():
                value = _text(item).casefold().removesuffix(".0")
                key = value.rstrip("/").split("/")[-1]
                if re.fullmatch(r"\d+" if label == "pmid" else r"pmc\d+", key):
                    result[label.upper()].add(key)
    return {key: values for key, values in result.items() if values}


def _source_notices(entry):
    """Flag possible gaps after detection; these hints never select a parser or provider."""
    if entry["database"] == "PubMed" and entry["format"] == "CSV":
        yield ("PubMed CSV: Citation is bibliographic text, not a citation count. "
               "Choose NBIB for abstracts and author affiliations when available.")
    if entry["database"] != "OpenAlex":
        return
    if re.search(r"(?:^|[\W_])(?:partial|incomplete|truncated|part[\W_]*\d+)(?:$|[\W_])",
                 entry["name"], re.I):
        yield "The filename suggests a partial export. Check the OpenAlex record total."

    frame, mapping = entry["frame"], entry["mapping"]
    # A work ID and its URL can both be present on the same row. Only flag
    # repetitions within the same identifier column.
    seen = defaultdict(set)
    for db, column, work in record_identifiers(frame, entry["format"]):
        if db == "OpenAlex":
            if work in seen[column]:
                yield "Repeated OpenAlex work IDs. Review the export for duplicate records."
                break
            seen[column].add(work)
    missing = [] if seen else ["OpenAlex work ID"]
    fields = set(mapping.values())
    for field in ("Title", "Source Title", "Publication Year", "DOI", "Cited by", "Abstract", "Affiliations"):
        if field not in fields:
            missing.append(field)
    if not fields.intersection({"Authors", "Author Full Names"}):
        missing.append("Authors")
    if missing:
        yield "Missing standard OpenAlex fields: " + ", ".join(missing) + "."

    def values(field):
        return _fields(frame, mapping, field).astype("string").str.strip().fillna("")

    authors = values("Author Full Names")
    authors = authors.where(authors.ne(""), values("Authors"))
    incomplete = authors.eq("") | values("Affiliations").eq("")
    for column in frame:
        label = _key(column)
        if label in {"is authors truncated", "is authorships truncated", "authors truncated"}:
            incomplete |= frame[column].astype("string").str.casefold().isin({"true", "1", "yes"})
        if label in {"authors count", "author count", "authorships count"}:
            expected = pd.to_numeric(frame[column], errors="coerce")
            incomplete |= expected.gt(authors.str.count(";") + 1).fillna(False)
        if (label in {"referenced works", "references", "cited references", "cr"}
                or mapping.get(column) == "Cited References Raw"):
            if frame[column].astype("string").str.len().ge(30_000).any():
                yield (f"OpenAlex {column} contains values of at least 30,000 characters. "
                       "Check for truncated reference lists.")
    if incomplete.any():
        yield (f"OpenAlex authorship metadata may be incomplete for {incomplete.sum():,} records. "
               "Review author names and affiliations before network analysis.")


def _record_fingerprint(frame, mapping):
    """Hash a multiset of complete rows, not just identifiers or mapped columns."""
    labels = [mapping.get(col, col) for col in frame]
    if len(labels) != len(set(labels)):
        labels = list(frame.columns)
    order = sorted(range(len(labels)), key=labels.__getitem__)
    digest = sha256(json.dumps(sorted(labels)).encode())
    hashes = []
    for row in frame.itertuples(index=False, name=None):
        values = [None if pd.isna(row[i]) else _text(row[i]) for i in order]
        hashes.append(sha256(json.dumps(values, ensure_ascii=False).encode()).digest())
    for item in sorted(hashes):
        digest.update(item)
    return digest.hexdigest()


def _compare(left, right, identifiers):
    first, second = identifiers[left["id"]], identifiers[right["id"]]
    common = first.keys() & second.keys()
    # Prefer the best covered shared identifier; never count a paper twice.
    basis = max(sorted(common), key=lambda k: (min(len(first[k]), len(second[k])), k == "DOI"), default=None)
    shared, overlap = None, None
    same_source = left["database"] == right["database"] and left["database"] not in {"Custom", "Unknown"}
    same_columns = set(left["frame"]) == set(right["frame"])
    same_profile = left["profile"] == right["profile"]
    if basis:
        a, b = first[basis], second[basis]
        shared = len(a & b)
        overlap = round(100 * shared / len(a | b), 2)
    if left["sha256"] == right["sha256"]:
        relation = "Identical file"
        recommendation = "Keep one copy."
    elif left["record_hash"] == right["record_hash"]:
        relation = "Equivalent records"
        recommendation = "Check provenance before excluding a copy."
    elif basis and a == b:
        relation = "Same identifiers · compare metadata"
        recommendation = "Compare coverage and citation counts before excluding either file."
    elif shared:
        relation = "Overlapping identifiers"
        recommendation = "Review updated records." if same_source else "Review shared papers across sources."
    elif basis:
        relation = "No shared identifiers"
        recommendation = ("Possible split export. Check the search before grouping."
                          if same_source and same_columns and same_profile else "Check search scope and coverage.")
    else:
        relation = "No comparable identifiers"
        recommendation = "Compare titles, years and search scope."
    if left["query"] and right["query"] and left["query"] != right["query"]:
        recommendation = "Different queries. Keep separate unless intentionally combining searches."
    return {
        "File A": left["id"] + " · " + left["name"], "File B": right["id"] + " · " + right["name"],
        "Result": relation, "Identifier": basis or "—", "Shared": shared,
        "Overlap (%)": overlap, "Recommendation": recommendation,
        "Distinct IDs A": len(first[basis]) if basis else None,
        "Distinct IDs B": len(second[basis]) if basis else None,
        "Same columns": same_columns, "Same source": same_source, "Same profile": same_profile,
        "Years A": left["coverage"]["Years"], "Years B": right["coverage"]["Years"],
    }


def _ordering_hints(entries, warnings):
    """Suggest sequence only inside a recognizable series; never infer a database or query."""
    numbered = defaultdict(list)
    for entry in entries:
        match = re.fullmatch(r"(.+?)[_ -](\d{1,8})", Path(entry["name"]).stem)
        if match and entry["include"]:
            key = (entry["collection"], entry["database"], match[1].casefold())
            numbered[key].append((int(match[2]), entry))
    for (_, _, base), parts in numbered.items():
        if len(parts) < 2:
            continue
        numbers = sorted(n for n, _ in parts)
        if len(set(numbers)) != len(numbers):
            warnings.append(f"Repeated part numbers for {base}. Check the order.")
            continue
        if numbers[0] > 1 or numbers[-1] - numbers[0] + 1 != len(numbers):
            warnings.append(f"Possible missing parts for {base}. Check the numbered sequence.")
        slots = sorted(entry["order"] for _, entry in parts)
        for slot, (number, entry) in zip(slots, sorted(parts)):
            entry.update(order=slot, part=number, series=base)


def _query(frame):
    for col in frame:
        if col.casefold() in {"search query", "query", "search string", "search terms"}:
            values = frame[col].dropna().astype(str).str.strip().unique()
            if len(values) == 1:
                return values[0]
    return ""


def inspect_imports(files) -> dict:
    """Parse each file by content. Invalid inputs stay visible but cannot be imported."""
    entries, warnings = [], []
    seen, queries, identifiers = {}, {}, {}
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for number, item in enumerate(files, 1):
        name, content = _bytes(item)
        digest = sha256(content).hexdigest()
        file_id = f"FILE_{number:04d}"
        entry = {
            "id": file_id, "name": name, "sha256": digest, "database": "Unknown",
            "format": "Unknown", "profile": "Unknown", "status": "Invalid", "evidence": [],
            "warnings": [], "records": 0, "frame": pd.DataFrame(), "mapping": {}, "coverage": {},
            "collection": "Dataset A", "order": number, "include": False, "timestamp": timestamp,
            "encoding": "", "delimiter": "", "query": "", "record_hash": "",
        }
        entries.append(entry)
        if digest in seen:
            first = seen[digest]
            entry.update({k: v for k, v in first.items() if k not in {"id", "name", "order", "include", "warnings"}})
            entry["warnings"] = [*first["warnings"], f"Identical content to {first['id']}. Excluded by default."]
            identifiers[file_id] = identifiers[first["id"]]
            continue
        try:
            frame, strategy = _read_upload_content(name, content)
            if frame.empty:
                raise InputError("No publication records found.")
            frame.columns = [str(column).strip() for column in frame]
            if INTERNAL_SOURCE_FILE_COLUMN in frame or not frame.columns.is_unique:
                raise InputError("Reserved or duplicate source column. Rename the column before importing.")
            kind = frame.attrs["format"]
            profile = detect_profile(frame, kind)
            if profile["database"] == "Scopus" and kind in {"BibTeX", "RIS"}:
                from .scopus_citation_formats import enrich_scopus_records

                frame = enrich_scopus_records(frame, kind)
                profile["mapping"] = suggest_mapping(frame, kind, "Scopus")
            mapping = profile["mapping"]
            query = _query(frame)
            if query:
                queries.setdefault(query, f"Query {len(queries) + 1}")
                entry["collection"] = queries[query]
            entry.update(
                profile, frame=frame, records=len(frame), format=kind, parser=strategy,
                encoding=frame.attrs.get("encoding", ""), delimiter=frame.attrs.get("delimiter", ""),
                warnings=[f"'{name}': {message}" for message in frame.attrs.get("parse_warnings", [])],
                include=True, query=query, coverage=_coverage(frame, mapping),
                record_hash=_record_fingerprint(frame, mapping),
            )
            identifiers[file_id] = _identifiers(frame, mapping)
            seen[digest] = entry
        except (ValueError, UnicodeError, RecursionError) as exc:
            entry["warnings"] = [str(exc)]
    if not entries:
        raise InputError("Upload at least one bibliographic file.")
    for entry in entries:
        entry["warnings"].extend(f"{entry['name']}: {notice}" for notice in _source_notices(entry))
    if any(item["database"] == "WoS" and item["format"] in {"XLS", "XLSX"}
           and "Abstract" in item["mapping"].values() for item in entries):
        warnings.append("Web of Science Excel exports can omit text around mathematical symbols. "
                        "For abstract analysis, prefer the tagged plain text export when available.")
    _ordering_hints(entries, warnings)
    comparisons = [_compare(a, b, identifiers) for a, b in combinations([
        f for f in entries if f["status"] != "Invalid"
    ], 2)]
    return {"files": entries, "overlaps": pd.DataFrame(comparisons), "warnings": warnings}


def _manifest_row(entry, selected, method):
    return {
        "File ID": entry["id"], "Uploaded filename": entry["name"], "SHA-256": entry["sha256"],
        "Record fingerprint": entry["record_hash"],
        "Detected database": DATABASE_DISPLAY_NAMES.get(entry["detected"], entry["detected"]),
        "Confirmed database": DATABASE_DISPLAY_NAMES.get(entry["database"], entry["database"]),
        "Format": entry["format"], "Profile": entry["profile"],
        "Detection": entry["status"], "Evidence": entry["evidence"], "Encoding": entry["encoding"],
        "Delimiter": {"\t": "Tab", ";": "Semicolon", ",": "Comma"}.get(entry["delimiter"], ""),
        "Records": entry["records"], "Recognized fields": len(entry["mapping"]),
        "Unmapped fields": len(entry["frame"].columns) - len(entry["mapping"]),
        "Collection": entry["collection"], "Order": entry["order"], "Included": selected,
        "Query": entry["query"], "Selection method": method, "Import date (UTC)": entry["timestamp"],
        "Mapping": entry["mapping"], "Warnings": entry["warnings"],
        **{f"{key} coverage" if key != "Years" else key: value for key, value in entry["coverage"].items()},
    }


def review_imports(inspection, decisions=None, collection=None, *, combine_dimensions=False):
    """Approve one collection. Explicit assignments prevent silent cross-query fusion."""
    if type(combine_dimensions) is not bool:
        raise InputError("combine_dimensions must be a boolean.")
    decisions = decisions or {}
    if set(decisions) - {entry["id"] for entry in inspection["files"]}:
        raise InputError("File decision does not belong to this inspection.")
    selected, rows, reviewed = [], [], []
    recalculate_overlap = False
    warnings = list(inspection["warnings"])
    for entry in inspection["files"]:
        choice = decisions.get(entry["id"], {})
        if set(choice) - {"database", "mapping", "order", "collection", "include"}:
            raise InputError("Unknown file review option.")
        if type(choice.get("include", True)) is not bool or not isinstance(choice.get("collection", ""), str):
            raise InputError("Include must be a boolean and the collection must be text.")
        if entry["status"] == "Invalid" and choice.get("include", True):
            raise InputError(f"{entry['name']}: {entry['warnings'][0]} Exclude this file or replace it.")
        db = choice.get("database", entry["database"])
        group = choice.get("collection", entry["collection"]).strip()
        included = choice.get("include", entry["include"]) and (collection is None or group == collection)
        item = {**entry, **choice, "collection": group, "detected": entry["database"], "database": db}
        if included:
            if not group or type(item["order"]) is not int or item["order"] < 1:
                raise InputError("Enter a collection name and a positive order for each included file.")
            if db not in DATABASES:
                raise InputError(f"Confirm the database for {item['name']}.")
            if db != entry["database"] and "mapping" not in choice:
                item["mapping"] = suggest_mapping(item["frame"], item["format"], db)
            item["mapping"] = _validate_mapping(item["mapping"], item["frame"].columns)
            if list(item["mapping"].items()) != list(entry["mapping"].items()):
                item["coverage"] = _coverage(item["frame"], item["mapping"])
                item["record_hash"] = _record_fingerprint(item["frame"], item["mapping"])
                recalculate_overlap = True
            recalculate_overlap |= db != entry["database"]
            selected.append(item)
            warnings.extend(item["warnings"])
        if entry["status"] != "Invalid":
            reviewed.append(item)
        method = "Reviewed" if choice else "Automatic"
        rows.append(_manifest_row(item, included, method))
    if not selected:
        raise InputError("Select at least one valid file for this collection.")
    if len({item["collection"] for item in selected}) != 1:
        raise InputError("Choose one collection to analyze. Different collections are kept separate.")
    if len(selected) > 1 and not all("collection" in decisions.get(item["id"], {}) for item in selected):
        raise InputError("Confirm the collection for each included file before combining them.")
    if len({item["order"] for item in selected}) != len(selected):
        raise InputError("Give each included file a different order.")
    selected.sort(key=lambda item: item["order"])
    if combine_dimensions:
        validate_dimensions_pair(selected)
    for row in rows:
        if row["Included"] and row["Confirmed database"] == "Dimensions":
            row["Dimensions mode"] = ("Combine by Publication ID" if combine_dimensions
                                      and row["Profile"] in {"Full record", "Bibliometric mapping"}
                                      else "Independent")
    overlaps = inspection["overlaps"]
    if recalculate_overlap and len(reviewed) > 1:
        identifiers = {item["id"]: _identifiers(item["frame"], item["mapping"]) for item in reviewed}
        overlaps = pd.DataFrame([_compare(a, b, identifiers) for a, b in combinations(reviewed, 2)])
    return {
        "selected": selected, "collection": selected[0]["collection"], "manifest": pd.DataFrame(rows),
        "overlaps": overlaps, "warnings": warnings, "combine_dimensions": combine_dimensions,
    }


def plan_for_sources(sources, modes):
    """The source-specific API explicitly declares one collection in source order."""
    files, declared = [], []
    for source, parts in sources.items():
        if source not in DATABASES:
            raise InputError(f"Unknown bibliographic source: {source}")
        mode = modes.get(source, "single")
        if not parts or mode not in {"single", "appendage"}:
            raise InputError(f"Choose single or appendage and upload at least one {source} file.")
        if mode == "single" and len(parts) != 1:
            raise InputError(f"Single-file mode accepts exactly one {source} file.")
        if mode == "appendage" and len(parts) < 2:
            raise InputError(f"Appendage requires at least two {source} files.")
        files.extend(parts)
        declared.extend([source] * len(parts))
    inspection = inspect_imports(files)
    choices = {}
    for entry, source in zip(inspection["files"], declared):
        if entry["status"] == "Invalid":
            raise InputError(entry["warnings"][0])
        if entry["database"] not in ("Unknown", source):
            raise InputError(f"{entry['name']} looks like {entry['database']}, not {source}.")
        choices[entry["id"]] = {"database": source, "collection": "Dataset A"}
    return review_imports(inspection, choices)


def source_verification(plan, source, *, include_raw=True):
    """Describe the approved files and assemble a raw stitched export when requested."""
    loaded, rows = [], []
    warnings = list(plan["warnings"])
    items = [item for item in plan["selected"] if item["database"] == source]
    columns = set()
    for item in items:
        columns.update(item["frame"].columns)
        if include_raw:
            data = _attach_source_filename(item["frame"], item["name"])
            loaded.append(LoadedFile(item["name"], source, data, item["parser"],
                                     Path(item["name"]).suffix, item.get("part"), item.get("series")))
        rows.append({"File": item["name"], "Part": item.get("part"), "Parser": item["parser"],
                     "Detected source": item["detected"], "Records": item["records"],
                     "Columns": len(item["frame"].columns),
                     "Status": "Ready with warning" if item["warnings"] else "Ready", **item["coverage"]})
    combined = pd.concat([part.data for part in loaded], ignore_index=True, sort=False) if loaded else None
    summary = {"Source": source, "Files": len(items), "Records": sum(x["records"] for x in items),
               "Columns (union)": len(columns)}
    return {"loaded": loaded, "combined": combined, "files": pd.DataFrame(rows),
            "summary": summary, "warnings": warnings}
