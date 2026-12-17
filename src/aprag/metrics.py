"""Eval metrics: retrieval (hit@k, MRR) and generation (citations, key facts, abstention)."""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Sequence
from pathlib import Path

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl"


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def article_of(chunk_id: str) -> str:
    """'art-25-a#2' -> '25-A', 'anexo#1' -> 'Anexo'."""
    head = chunk_id.split("#", 1)[0]
    if head == "anexo":
        return "Anexo"
    return head.removeprefix("art-").upper()


def normalize_citation(label: str) -> str:
    """'Art. 25-A' -> '25-A'."""
    return label.replace("Art.", "").replace("art.", "").strip().upper()


def first_relevant_rank(retrieved: Sequence[str], expected: Sequence[str]) -> int | None:
    """1-based rank of the first chunk whose article is expected, or None."""
    wanted = {e.upper() for e in expected}
    for rank, chunk_id in enumerate(retrieved, start=1):
        if article_of(chunk_id).upper() in wanted:
            return rank
    return None


def hit_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    rank = first_relevant_rank(retrieved[:k], expected)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(retrieved: Sequence[str], expected: Sequence[str]) -> float:
    rank = first_relevant_rank(retrieved, expected)
    return 1.0 / rank if rank else 0.0


def fold(text: str) -> str:
    """Lowercase and strip accents, so 'Ônus' matches 'onus'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def key_fact_recall(answer: str, key_facts: Sequence[Sequence[str]]) -> float:
    """Share of facts present in the answer; each fact is a list of accepted spellings."""
    if not key_facts:
        return 1.0
    folded = fold(answer)
    found = sum(1 for alternatives in key_facts if any(fold(a) in folded for a in alternatives))
    return found / len(key_facts)


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile (no interpolation), enough for a few dozen samples."""
    if not values:
        return math.nan
    ordered = sorted(values)
    idx = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[idx]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan
