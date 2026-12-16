"""Content-based readers for bibliographic uploads."""

from __future__ import annotations

import csv
import zipfile
import io
import re
import unicodedata
from dataclasses import dataclass
from itertools import dropwhile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .wos_categories import wc_continuation_separator

INTERNAL_SOURCE_FILE_COLUMN = "__chronotome_source_file__"
_DOI_PREFIX_PATTERN = re.compile(
    r"^(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)",
    flags=re.IGNORECASE,
)
_MISSING_DOI_TOKENS = {"", "na", "n/a", "nan", "none", "null", "<na>"}
_WOS_MULTIVALUE_TAGS = {"AU", "AF", "C1", "CR", "DE", "ID", "WC", "SC", "WE", "FU"}
_WOS_KEYWORD_TAGS = {"DE", "ID"}
_WOS_STYLE = re.compile(r"<(italic|bold|monospace|INF|SUP)>([^<>]*)</\1>")
_WOS_SYMBOLS = {
    "&lt;": "<", "&gt;": ">", "&amp;": "&", "&quot;": '"', "&apos;": "'",
    "<middle dot>": "·", "<black square>": "■", "<spacing diaeresis>": "¨", "<circle plus>": "⊕",
}
_WOS_SYMBOL = re.compile("|".join(map(re.escape, _WOS_SYMBOLS)))
_TITLE_HEADERS = {"Title", "Article Title", "TI"}
_TAGGED_WOS_START = re.compile(
    r"^(?:(?:FN|VR|PT|TI) |UT +(?:WOS:|(?:https?://(?:api\.)?openalex\.org/(?:works/)?|OpenAlex:\s*)?W\d))",
    re.IGNORECASE,
)
_DELIMITED_TI_HEADER = re.compile(r"^TI +[,;\t]")
_WOS_TAG = re.compile(r"^[A-Z][A-Z0-9] ")
_INVALID_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_CITED_REFERENCE_RAW_COLUMNS = {
    "References",
    "CR",
    "Cited References",
    "Cited references",
    "Cited References Raw",
}
_MISSING_REFERENCE_TOKENS = _MISSING_DOI_TOKENS - {""}


class InputError(ValueError):
    """Raised when an uploaded bibliometric export cannot be used."""


def _validate_text(text: str, line: int | None = None) -> None:
    """Keep tabs and line breaks but reject characters that cannot round-trip to XLSX."""
    if match := _INVALID_CONTROL.search(text):
        location = f" at line {line}" if line else ""
        raise InputError(f"Invalid control character U+{ord(match[0]):04X}{location}. Check the export encoding.")


def normalize_doi(value: object) -> str | pd.NA:
    """Return the canonical permissive DOI representation used by all stages."""
    if value is None:
        return pd.NA
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and missing:
        return pd.NA
    text = unicodedata.normalize("NFKC", str(value)).strip()
    while _DOI_PREFIX_PATTERN.match(text):
        text = _DOI_PREFIX_PATTERN.sub("", text, count=1).strip()
    text = re.sub(r"\s+", "", text)
    text = text.rstrip(".,;").casefold()
    return pd.NA if text in _MISSING_DOI_TOKENS else text


@dataclass
class LoadedFile:
    """A parsed upload together with its detected bibliographic source."""

    name: str
    source: str
    data: pd.DataFrame
    parse_strategy: str = ""
    extension: str = ""
    part_number: int | None = None
    series_name: str | None = None


def _attach_source_filename(frame: pd.DataFrame, filename: str) -> pd.DataFrame:
    """Attach a basename-only ingestion marker without accepting column collisions."""
    if INTERNAL_SOURCE_FILE_COLUMN in frame.columns:
        raise InputError(
            f"The upload contains Chronotome's reserved internal column "
            f"'{INTERNAL_SOURCE_FILE_COLUMN}'. Rename that source column and upload it again."
        )
    annotated = frame.copy(deep=False)
    annotated[INTERNAL_SOURCE_FILE_COLUMN] = Path(str(filename).replace("\\", "/")).name
    return annotated


_RECOGNIZED_HEADERS = _TITLE_HEADERS.union({
    "Authors", "Author full names", "Source title", "Year", "Cited by", "DOI", "Abstract",
    "Author Keywords", "Index Keywords", "Affiliations", "References", "Publication Year",
    "Publication ID", "PubYear", "PMID", "Author Full Names", "Source Title", "Addresses",
    "Times Cited, WoS Core", "PY", "AU", "AF", "SO", "AB", "DI", "TC",
})


def _filename_basename(value: object) -> str:
    """Return a portable filename without exposing a client-side path."""
    basename = Path(str(value).replace("\\", "/")).name.strip()
    return basename or "upload.csv"


def _bytes(uploaded_file) -> tuple[str, bytes]:
    name = _filename_basename(getattr(uploaded_file, "name", "upload.csv"))
    if isinstance(uploaded_file, (bytes, bytearray)):
        return name, bytes(uploaded_file)
    if hasattr(uploaded_file, "getvalue"):
        return name, uploaded_file.getvalue()
    if hasattr(uploaded_file, "read"):
        pos = uploaded_file.tell() if hasattr(uploaded_file, "tell") else None
        content = uploaded_file.read()
        if pos is not None and hasattr(uploaded_file, "seek"):
            uploaded_file.seek(pos)
        return name, content
    raise InputError("The uploaded object is not a readable file.")


def _text_encodings(content: bytes) -> tuple[str, ...]:
    if content.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return ("utf-32",)
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return ("utf-16",)
    if content.startswith(b"\xef\xbb\xbf"):
        return ("utf-8-sig",)
    return ("utf-8", "cp1252")


def _text_stream(content: bytes, encoding: str) -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(content), encoding=encoding, errors="strict", newline="")


def _wos_display_text(text: str) -> str:
    """Read inline typography as text without treating scientific notation as HTML."""
    if "<" in text:
        # A subscript may itself contain a chemical formula with subscripts.
        for _ in range(2):
            text, count = _WOS_STYLE.subn(r"\2", text)
            if not count:
                break
        text = re.sub(r"(?<=[a-zA-Z])<acute accent>", "", text)
        text = re.sub(r" ?(?:<br */> *)+", " ", text)
    if "<" in text or "&" in text:
        text = _WOS_SYMBOL.sub(lambda m: _WOS_SYMBOLS[m[0]], text)
    return text


def _read_tagged_wos(lines: Iterable[str]) -> pd.DataFrame:
    records: list[dict[str, str]] = []
    current: dict[str, str] = {}
    current_tag: str | None = None
    warnings: list[str] = []

    def finish_record(recovered: bool = False) -> None:
        nonlocal current, current_tag
        if current:
            for tag in ("TI", "AB", "DE", "ID"):
                if tag in current:
                    current[tag] = _wos_display_text(current[tag])
            records.append(current)
            if recovered:
                warnings.append(f"Tagged record {len(records)} has no ER terminator; its boundary was recovered.")
        current, current_tag = {}, None

    for line_number, line in enumerate(lines, 1):
        _validate_text(line, line_number)
        boundary = line.rstrip()
        if boundary in {"ER", "EF"}:
            finish_record(recovered=boundary == "EF")
        elif _WOS_TAG.match(line):
            current_tag = line[:2]
            if current_tag in {"FN", "VR"}:
                finish_record(recovered=True)
                continue
            # Some tagged records put UT before PT. Do not detach the
            # accession from its title when recovering a missing ER marker.
            if (current_tag == "PT" and current and current.keys() != {"UT"}) or (
                current_tag == "UT" and "UT" in current and "TI" in current
            ):
                tag = current_tag
                finish_record(recovered=True)
                current_tag = tag
            value = line[3:].strip()
            if current_tag in current and value:
                separator = "; " if current_tag in _WOS_MULTIVALUE_TAGS else " "
                previous = current[current_tag]
                if current_tag in _WOS_KEYWORD_TAGS and previous.endswith(";"):
                    separator = " "
                current[current_tag] = previous + separator + value if previous else value
            else:
                current.setdefault(current_tag, value)
        elif line.startswith("   ") and current_tag:
            value = line.strip()
            if value:
                separator = "; " if current_tag in _WOS_MULTIVALUE_TAGS else " "
                previous = current[current_tag]
                # DE and ID wrap at word boundaries. Only a printed semicolon
                # or a repeated tag separates entries, unlike one-author-per-line AU.
                if current_tag in _WOS_KEYWORD_TAGS:
                    separator = " "
                elif current_tag == "WC":
                    separator = wc_continuation_separator(previous, value)
                current[current_tag] = previous + separator + value if previous else value
    finish_record(recovered=True)
    result = pd.DataFrame(records)
    result.attrs["parse_warnings"] = warnings
    return result


def parse_wos_plaintext(content: bytes) -> pd.DataFrame:
    """Parse tagged WoS records without replacing undecodable characters."""
    for encoding in _text_encodings(content):
        try:
            with _text_stream(content, encoding) as source:
                return _read_tagged_wos(source)
        except UnicodeDecodeError:
            continue
    raise InputError("Could not decode tagged Web of Science text. Re-export as UTF-8 or UTF-16.")


def _reference_upload_value(value: object) -> object:
    """Preserve a present blank reference cell while retaining missing tokens."""
    if value is None:
        return pd.NA
    text = str(value)
    stripped = text.strip()
    if not stripped:
        return ""
    if stripped.casefold() in _MISSING_REFERENCE_TOKENS:
        return pd.NA
    return text


def _overlay_uploaded_reference_columns(
    frame: pd.DataFrame,
    preserved: pd.DataFrame,
    reference_columns: list[object],
) -> pd.DataFrame:
    """Overlay reference fields reread without changing other NA parsing."""
    if len(preserved) != len(frame):
        raise InputError("Could not preserve cited-reference cells while reading the upload.")
    for column in reference_columns:
        frame[column] = pd.Series(
            preserved[column].to_numpy(dtype=object, copy=False),
            index=frame.index,
            dtype="object",
        )
    return frame


def _read_excel_preserving_empty_references(bio: io.BytesIO) -> pd.DataFrame:
    """Read a workbook while distinguishing blank raw references from missing."""
    bio.seek(0)
    with pd.ExcelFile(bio) as book:
        # Inspect the original header before pandas renames duplicates to ".1", ".2", ...
        first = book.parse(header=None, nrows=1, keep_default_na=False)
        if first.empty:
            raise InputError("Workbook has no column names.")
        names = [str(value).strip() for value in first.iloc[0] if str(value).strip()]
        if len(set(names)) != len(names):
            raise InputError("Workbook contains duplicate column names. Rename or remove them before uploading.")
        frame = book.parse()
        reference_columns = [
            column for column in frame.columns if str(column).strip() in _CITED_REFERENCE_RAW_COLUMNS
        ]
        if not reference_columns:
            return frame
        preserved = book.parse(
            usecols=reference_columns,
            keep_default_na=False,
            converters={column: _reference_upload_value for column in reference_columns},
        )
    return _overlay_uploaded_reference_columns(frame, preserved, reference_columns)


def _delimited_header(source: io.TextIOWrapper, delimiter: str, quoting: int) -> list[str]:
    source.seek(0)
    reader = csv.reader(dropwhile(lambda line: not line.strip() and delimiter not in line, source), delimiter=delimiter,
                        quoting=quoting, strict=True)
    return [column.strip() for column in next(reader, [])]


def _validate_delimited_rows(source: io.TextIOWrapper, delimiter: str, quoting: int,
                             width: int, name: str) -> None:
    """Check row widths and quoting without holding decoded copies of the upload."""
    source.seek(0)
    last_line = ""

    def checked_lines():
        nonlocal last_line
        for number, line in enumerate(source, 1):
            _validate_text(line, number)
            last_line = line
            yield line

    reader = csv.reader(checked_lines(), delimiter=delimiter, quoting=quoting, strict=True)
    try:
        for row in reader:
            if (last_line.strip() or delimiter in last_line) and len(row) != width:
                raise InputError(
                    f"'{name}' has {len(row)} fields in the record ending on line {reader.line_num}; "
                    f"the header has {width}. No records were skipped. Check the export's delimiters and quoting."
                )
    except csv.Error as exc:
        raise InputError(
            f"'{name}' contains malformed quoting near line {reader.line_num}. No records were skipped. "
            "Check quoting or re-export the file."
        ) from exc


def _read_delimited_export(content: bytes, source: io.TextIOWrapper, name: str) -> tuple[pd.DataFrame, str]:
    csv.field_size_limit(max(csv.field_size_limit(), len(content)))
    candidates = []
    for delimiter in ("\t", ",", ";"):
        # A WoS TSV may contain literal quotes, but quoted headers indicate CSV quoting.
        modes = (csv.QUOTE_NONE, csv.QUOTE_MINIMAL) if delimiter == "\t" else (csv.QUOTE_MINIMAL,)
        for quoting in modes:
            try:
                header = _delimited_header(source, delimiter, quoting)
            except csv.Error:
                continue
            if len(header) > 1 or _TITLE_HEADERS.intersection(header):
                candidates.append((delimiter, quoting, header))
    if not candidates:
        raise InputError(f"'{name}' has no recognizable bibliographic records or delimited header.")

    # Known fields distinguish formats, including WoS text with quoted
    # column names. Equal headers retain the legacy TSV quoting preference.
    candidates.sort(
        key=lambda candidate: (len(_RECOGNIZED_HEADERS.intersection(candidate[2])), len(candidate[2]),
                               -sum(col.startswith('"') for col in candidate[2])),
        reverse=True,
    )
    selected_delimiter, _, selected_header = candidates[0]
    failures = []
    for delimiter, quoting, header in candidates:
        if delimiter != selected_delimiter or header != selected_header:
            continue
        named_columns = [column for column in header if column]
        if len(set(named_columns)) != len(named_columns):
            raise InputError(f"'{name}' contains duplicate column names. Rename or remove them before uploading.")
        try:
            _validate_delimited_rows(source, delimiter, quoting, len(header), name)
        except InputError as exc:
            failures.append(exc)
            continue
        break
    else:
        raise failures[0]

    # Integer-position converters let the C reader preserve empty reference
    # cells in one pass while retaining normal NA handling in other columns.
    converters = {index: _reference_upload_value for index, column in enumerate(header)
                  if column in _CITED_REFERENCE_RAW_COLUMNS}
    # These are labels, not quantities. Numeric inference loses leading zeros
    # (e.g. ISSN 03029743) and adds a decimal suffix when a row is blank.
    literal_fields = {"ISSN", "ISBN", "Art. No.", "Page start", "Page end", "Author(s) ID"}
    dtypes = {i: str for i, column in enumerate(header) if column in literal_fields}
    try:
        frame = pd.read_csv(
            io.BytesIO(content), sep=delimiter, encoding=source.encoding, engine="c",
            on_bad_lines="error", quoting=quoting, low_memory=False, converters=converters, dtype=dtypes,
        )
    except pd.errors.ParserError as exc:
        raise InputError(f"Could not read '{name}': {exc}") from exc
    frame.columns = [str(column).strip() for column in frame.columns]
    label = {",": "Comma-delimited CSV", "\t": "Tab-delimited text", ";": "Semicolon-delimited CSV"}[delimiter]
    literal_quotes = "; literal quotes" if quoting == csv.QUOTE_NONE else ""
    frame.attrs.update(format="TSV" if delimiter == "\t" else "CSV", delimiter=delimiter, encoding=source.encoding)
    return frame, f"{label} ({source.encoding}{literal_quotes})"


def _check_xlsx(content: bytes) -> None:
    """Check the container before letting a workbook reader expand it."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        members = archive.infolist()
        names = {entry.filename for entry in members}
        if not {"[Content_Types].xml", "xl/workbook.xml"} <= names:
            raise InputError("ZIP data is not an XLSX workbook.")
        if len(members) > 10000 or len(members) != len(names) or sum(
            entry.file_size for entry in members
        ) > 512 * 1024**2:
            raise InputError("Workbook exceeds safe unpacking limits or has duplicate entries.")
        if any(entry.flag_bits & 1 or entry.filename.lower().endswith("vbaproject.bin") for entry in members):
            raise InputError("Encrypted or macro-enabled workbooks are not supported.")


_NATIVE_START = re.compile(r"^(?:[<{\[@%]|PMID\s*-\s*|TY\s*-\s*|Scopus\s*$)", re.I)


def _read_upload_content(name: str, content: bytes) -> tuple[pd.DataFrame, str]:
    if not content or content.isspace():
        raise InputError(f"'{name}' is empty.")
    if content.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")):
        try:
            xlsx = content.startswith(b"PK")
            if xlsx:
                _check_xlsx(content)
            frame = _read_excel_preserving_empty_references(io.BytesIO(content))
            frame.attrs["format"] = "XLSX" if xlsx else "XLS"
            return frame, "Excel workbook"
        except InputError:
            raise
        except Exception as exc:
            raise InputError(f"Could not read the Excel workbook '{name}': {exc}") from exc
    if content.startswith((b"%PDF-", b"MZ", b"\x7fELF", b"\x89PNG", b"\x1f\x8b", b"PK\x05\x06")):
        raise InputError("Unsupported binary file. Upload bibliographic records.")
    for encoding in _text_encodings(content):
        try:
            with _text_stream(content, encoding) as source:
                first_line = next((line for line in source if line.strip()), "")
                _validate_text(first_line)
                if not first_line:
                    raise InputError(f"'{name}' has no usable text header.")
                if _NATIVE_START.match(first_line.lstrip()):
                    from .native_readers import read_native
                    source.seek(0)
                    text = source.read()
                    _validate_text(text)
                    try:
                        native = read_native(text)
                    except ValueError as exc:
                        raise InputError(str(exc)) from exc
                    if native is None:
                        raise InputError("Unsupported structured record format.")
                    frame, kind = native
                    frame.attrs.update(format=kind, encoding=encoding)
                    return frame, f"{kind} ({encoding})"
                if _TAGGED_WOS_START.match(first_line) and not _DELIMITED_TI_HEADER.match(first_line):
                    source.seek(0)
                    frame = _read_tagged_wos(source)
                    if not frame.empty and "TI" in frame:
                        frame.attrs.update(format="Tagged text", encoding=encoding)
                        return frame, f"Tagged plaintext ({encoding})"
                    raise InputError(f"'{name}' contains no usable tagged records with a TI title field.")
                # Some Dimensions exports precede their table with a search description.
                if re.match(r'^"?Data source:\s*Dimensions\b', first_line, re.I):
                    preamble = first_line.strip()
                    payload = source.read().lstrip("\r\n").encode(encoding)
                    with _text_stream(payload, encoding) as body:
                        frame, strategy = _read_delimited_export(payload, body, name)
                        frame.attrs["preamble"] = preamble
                        return frame, strategy
                return _read_delimited_export(content, source, name)
        except UnicodeDecodeError:
            continue
    raise InputError(f"Could not decode '{name}'. Re-export as UTF-8 or UTF-16.")


def read_uploaded_file_detailed(uploaded_file) -> tuple[pd.DataFrame, str]:
    """Read an upload and report the parser strategy that succeeded."""
    return _read_upload_content(*_bytes(uploaded_file))


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read a delimited, tagged text, or Excel bibliographic export."""
    return read_uploaded_file_detailed(uploaded_file)[0]


def inspect_source_uploads(uploaded_files, source: str, mode: str = "single") -> dict:
    """Inspect an explicitly grouped source using the same evidence as the file-first API."""
    from .import_review import plan_for_sources, source_verification

    plan = plan_for_sources({source: uploaded_files}, {source: mode})
    return source_verification(plan, source)
