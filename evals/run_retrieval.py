"""Retrieval eval: hit@k and MRR for each embedding preset x retrieval mode. No LLM, no cost.

uv run python evals/run_retrieval.py --embed gemma minilm --out evals/results/retrieval.json
uv run python evals/run_retrieval.py --embed gemma --gate-mode dense --min-hit-at-5 0.9
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from aprag.cli import load_dotenv
from aprag.metrics import hit_at_k, load_golden, mean, reciprocal_rank
from aprag.store import MODES, Store

POOL = 10


def evaluate(store: Store, questions: list[dict]) -> dict:
    out: dict = {"preset": store.preset.key, "model": store.preset.model_name, "modes": {}}
    for mode in MODES:
        rows = []
        # one untimed call per mode, so model load and the first connection do not land in the
        # first mode's latency
        store.search(questions[0]["question"], k=POOL, mode=mode)
        start = time.perf_counter()
        for q in questions:
            retrieved = [h.chunk_id for h in store.search(q["question"], k=POOL, mode=mode)]
            rows.append(
                {
                    "id": q["id"],
                    "retrieved": retrieved,
                    "hit@3": hit_at_k(retrieved, q["expected_articles"], 3),
                    "hit@5": hit_at_k(retrieved, q["expected_articles"], 5),
                    "hit@10": hit_at_k(retrieved, q["expected_articles"], 10),
                    "rr": reciprocal_rank(retrieved, q["expected_articles"]),
                }
            )
        elapsed = time.perf_counter() - start
        out["modes"][mode] = {
            "hit@3": mean([r["hit@3"] for r in rows]),
            "hit@5": mean([r["hit@5"] for r in rows]),
            "hit@10": mean([r["hit@10"] for r in rows]),
            "mrr@10": mean([r["rr"] for r in rows]),
            "ms_per_query": 1000 * elapsed / len(rows),
            "misses@5": [r["id"] for r in rows if not r["hit@5"]],
            "rows": rows,
        }
    out["sparse_empty"] = {
        op: sum(1 for q in questions if not store.sparse(q["question"], limit=1, operator=op))
        for op in ("and", "or")
    }
    return out


def main() -> int:
    load_dotenv()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", nargs="+", default=["gemma"])
    ap.add_argument("--ingest", action="store_true", help="rebuild each table first")
    ap.add_argument("--raw", action="store_true", help="with --ingest: embed text with amendment notes")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gate-mode", default="dense", choices=MODES)
    ap.add_argument("--min-hit-at-5", type=float, default=None, help="fail (exit 1) below this")
    args = ap.parse_args()

    questions = [q for q in load_golden() if not q["should_abstain"]]
    report = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_questions": len(questions),
        "runs": [],
    }
    for key in args.embed:
        store = Store(key)
        if args.ingest:
            store.ingest(clean=not args.raw)
        report["runs"].append(evaluate(store, questions))

    print(f"{len(questions)} in-scope questions; pool={POOL}\n")
    print("| embedding | mode | hit@3 | hit@5 | hit@10 | MRR@10 | ms/query |")
    print("|---|---|---|---|---|---|---|")
    for run in report["runs"]:
        for mode, m in run["modes"].items():
            print(
                f"| {run['preset']} | {mode} | {m['hit@3']:.2f} | {m['hit@5']:.2f} | {m['hit@10']:.2f}"
                f" | {m['mrr@10']:.2f} | {m['ms_per_query']:.0f} |"
            )
        print(
            f"\n{run['preset']}: full-text side empty for {run['sparse_empty']['and']}/{len(questions)}"
            f" questions with AND (library), {run['sparse_empty']['or']}/{len(questions)} with OR"
        )
        for mode, m in run["modes"].items():
            print(f"  misses@5 {mode}: {', '.join(m['misses@5']) or '-'}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwritten {args.out}")

    if args.min_hit_at_5 is not None:
        gate = report["runs"][0]["modes"][args.gate_mode]["hit@5"]
        if gate < args.min_hit_at_5:
            print(f"GATE FAILED: hit@5 {gate:.2f} < {args.min_hit_at_5:.2f} ({args.gate_mode})")
            return 1
        print(f"gate ok: hit@5 {gate:.2f} >= {args.min_hit_at_5:.2f} ({args.gate_mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
