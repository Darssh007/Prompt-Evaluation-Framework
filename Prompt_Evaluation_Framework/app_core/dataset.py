"""Dataset loading and validation (CSV / JSON) with question + reference support."""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, List, Optional, Union

import pandas as pd

from utils.helpers import SAMPLE_DATASET_PATH

MAX_ROWS = 500
MAX_BYTES = 5 * 1024 * 1024
MAX_QUESTION_CHARS = 4000
QUESTION_ALIASES = ["question", "questions", "prompt", "query", "input"]
REFERENCE_ALIASES = ["reference_answer", "reference", "answer", "expected", "expected_answer", "ground_truth", "gold"]
ID_ALIASES = ["id", "qid", "index"]
STANDARD_COLUMNS = ["id", "question", "reference_answer"]


class DatasetError(ValueError):
    """Raised when a dataset file cannot be used."""


@dataclass
class LoadedDataset:
    data: pd.DataFrame
    warnings: List[str] = field(default_factory=list)
    source: str = ""

    @property
    def has_references(self) -> bool:
        return bool(self.data["reference_answer"].astype(str).str.strip().ne("").any())

    @property
    def reference_count(self) -> int:
        return int(self.data["reference_answer"].astype(str).str.strip().ne("").sum())

    def __len__(self) -> int:
        return len(self.data)


def _pick(columns: List[str], aliases: List[str]) -> Optional[str]:
    lowered = {str(c).strip().lower().replace(" ", "_"): c for c in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def _read_bytes(source: Union[str, Path, bytes, BinaryIO]) -> bytes:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetError(f"File not found: {path}")
        return path.read_bytes()
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        return source.read()
    raise DatasetError("Unsupported dataset source.")


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise DatasetError("Could not decode the file; please save it as UTF-8.")


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter used in the header line (comma unless another is clearly dominant)."""
    header = text.lstrip("\ufeff").splitlines()[0] if text.strip() else ""
    counts = {d: header.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] > counts[","] else ","


def _frame_from_json(text: str) -> pd.DataFrame:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid JSON file: {exc.msg} (line {exc.lineno}, column {exc.colno}).") from exc
    if isinstance(obj, dict):
        for key in ("data", "items", "examples", "records", "questions", "dataset"):
            if isinstance(obj.get(key), list):
                obj = obj[key]
                break
        else:
            raise DatasetError("JSON object must contain a list under 'data', 'questions' or similar.")
    if not isinstance(obj, list) or not obj:
        raise DatasetError("JSON must be a non-empty list of records.")
    records = []
    for item in obj:
        if isinstance(item, str):  # a bare list of questions is fine
            records.append({"question": item})
        elif isinstance(item, dict):
            records.append(item)
        else:
            raise DatasetError("Every JSON entry must be an object or a question string.")
    return pd.DataFrame(records)


def normalize_frame(df: pd.DataFrame, source: str = "") -> LoadedDataset:
    """Validate and standardise a frame to columns: id, question, reference_answer."""
    if df is None or df.empty:
        raise DatasetError("The dataset is empty.")
    columns = list(df.columns)
    q_col = _pick(columns, QUESTION_ALIASES)
    if q_col is None:
        raise DatasetError(f"No question column found. Expected one of: {', '.join(QUESTION_ALIASES)}. Found: {', '.join(map(str, columns))}.")
    r_col = _pick(columns, REFERENCE_ALIASES)
    i_col = _pick(columns, ID_ALIASES)
    warnings: List[str] = []

    out = pd.DataFrame({
        "question": df[q_col].fillna("").astype(str).str.strip(),
        "reference_answer": df[r_col].fillna("").astype(str).str.strip() if r_col else "",
    })
    out["id"] = df[i_col].astype(str) if i_col else ""
    before = len(out)
    out = out[out["question"] != ""]
    if len(out) < before:
        warnings.append(f"Removed {before - len(out)} row(s) with an empty question.")
    before = len(out)
    out = out.drop_duplicates(subset=["question"], keep="first")
    if len(out) < before:
        warnings.append(f"Removed {before - len(out)} duplicate question(s).")
    if out.empty:
        raise DatasetError("No usable rows: every question is empty.")
    too_long = out["question"].str.len() > MAX_QUESTION_CHARS
    if too_long.any():
        raise DatasetError(f"{int(too_long.sum())} question(s) exceed {MAX_QUESTION_CHARS} characters.")
    if len(out) > MAX_ROWS:
        warnings.append(f"Dataset truncated to the first {MAX_ROWS} rows (had {len(out)}).")
        out = out.head(MAX_ROWS)
    if r_col is None:
        warnings.append("No reference column found: Accuracy cannot be scored and Completeness/Conciseness use fallback rules.")
    else:
        missing = int((out["reference_answer"] == "").sum())
        if missing == len(out):
            warnings.append("The reference column is empty: reference-based scoring is disabled.")
        elif missing:
            warnings.append(f"{missing} row(s) have no reference answer; Accuracy is skipped for them.")
    out = out.reset_index(drop=True)
    blank = out["id"].str.strip().isin(["", "nan"])
    out.loc[blank, "id"] = [str(i + 1) for i in out.index[blank]]
    return LoadedDataset(out[STANDARD_COLUMNS], warnings, source)


def load_dataset(source: Union[str, Path, bytes, BinaryIO], filename: Optional[str] = None) -> LoadedDataset:
    """Load a CSV or JSON dataset from a path, bytes or uploaded file object."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else getattr(source, "name", ""))
    suffix = Path(name).suffix.lower()
    if suffix not in (".csv", ".json"):
        raise DatasetError(f"Unsupported file type '{suffix or 'unknown'}'. Please upload a .csv or .json file.")
    raw = _read_bytes(source)
    if not raw.strip():
        raise DatasetError("The uploaded file is empty.")
    if len(raw) > MAX_BYTES:
        raise DatasetError(f"File is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    text = _decode(raw)
    try:
        if suffix == ".csv":
            df = pd.read_csv(io.StringIO(text), sep=_detect_delimiter(text), dtype=str, keep_default_na=False,
                             skip_blank_lines=False)
        else:
            df = _frame_from_json(text)
    except DatasetError:
        raise
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError, csv.Error) as exc:
        raise DatasetError(f"Could not parse the {suffix[1:].upper()} file: {exc}") from exc
    return normalize_frame(df, source=Path(name).name)


def load_sample_dataset() -> LoadedDataset:
    return load_dataset(SAMPLE_DATASET_PATH)


def dataset_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataset_to_json_bytes(df: pd.DataFrame) -> bytes:
    return json.dumps(df.to_dict(orient="records"), indent=2, ensure_ascii=False).encode("utf-8")
