"""Small, dependency-light helpers shared across the framework."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_dataset.csv"
TEMPLATES_PATH = DATA_DIR / "templates.json"

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | {"also", "would", "could", "like"}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp(fmt: str = "%Y%m%d_%H%M%S") -> str:
    return datetime.now().strftime(fmt)


def safe_filename(name: str, default: str = "file") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._")
    return cleaned[:80] or default


def words(text: str) -> List[str]:
    """Lower-cased word tokens (alphanumeric, keeps simple apostrophes)."""
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def stem(token: str) -> str:
    """A deliberately tiny suffix stripper so 'planets' matches 'planet'.

    This is *not* a linguistic stemmer; it only normalises the most common
    English plural / verb suffixes to improve heuristic overlap scores.
    """
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def content_terms(text: str) -> List[str]:
    """Stop-word filtered, stemmed tokens used for overlap based metrics."""
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 1]


def sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text or "") if s and s.strip()]


def clamp(value: float, low: float = 0.0, high: float = 10.0) -> float:
    return max(low, min(high, float(value)))


def xml_escape(text: str) -> str:
    """Escape text for ReportLab Paragraph markup."""
    return str(text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
