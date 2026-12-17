"""Generation eval: run the agent on every golden question and score the answers.

    uv run python evals/run_generation.py --backend claude-cli --out evals/results/generation_cli.json
    uv run python evals/run_generation.py --backend api --out evals/results/generation_api.json

Metrics (in-scope = questions the regulation answers; out-of-scope = it does not):
  answer rate          in-scope questions answered instead of abstained
  correct citation     answered in-scope where a cited article is one of the expected ones
  grounded citations   cited articles that appear in the excerpts the model was given
  key-fact recall      share of expected facts present in the answer (accent-insensitive;
                       an abstention scores 0)
  abstention           out-of-scope questions correctly refused
  latency / cost       per question, end to end (retrieval + every LLM call)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from aprag.agent import PROMPT_VERSION, build_agent, parse_citations, summarize_run
from aprag.cli import load_dotenv
from aprag.llm import make_llm, usd_brl
from aprag.metrics import article_of, key_fact_recall, load_golden, mean, normalize_citation, percentile
from aprag.store import MODES, Store


def score(q: dict, run: dict) -> dict:
    cited = [normalize_citation(c) for c in run["citations"]]
    given = {article_of(cid).upper() for cid in run["kept"]}
    expected = {e.upper() for e in q["expected_articles"]}
    row = {
        "id": q["id"],
        "question": q["question"],
        "should_abstain": q["should_abstain"],
        "abstained": run["abstained"],
        "answer": run["answer"],
        "citations": cited,
        "retrieved": run["retrieved"],
        "kept": run["kept"],
        "latency_s": run["latency_s"],
        "llm_calls": run["llm_calls"],
        "input_tokens": run["input_tokens"],
        "output_tokens": run["output_tokens"],
        "cost_brl": run["cost_brl"],
        "estimated": run["estimated"],
    }
    if not q["should_abstain"]:
        row["correct_citation"] = bool(set(cited) & expected) if not run["abstained"] else False
        row["key_fact_recall"] = 0.0 if run["abstained"] else key_fact_recall(run["answer"], q["key_facts"])
    row["grounded"] = [c in given for c in cited]
    return row


def summarize(rows: list[dict]) -> dict:
    ins = [r for r in rows if not r["should_abstain"]]
    outs = [r for r in rows if r["should_abstain"]]
    answered = [r for r in ins if not r["abstained"]]
    grounded = [g for r in rows for g in r["grounded"]]
    lat = [r["latency_s"] for r in rows]
    return {
        "n_in_scope": len(ins),
        "n_out_of_scope": len(outs),
        "answer_rate": len(answered) / len(ins) if ins else None,
        "correct_citation_rate": mean([1.0 if r["correct_citation"] else 0.0 for r in answered]),
        "correct_citation_over_all_in_scope": mean([1.0 if r["correct_citation"] else 0.0 for r in ins]),
        "grounded_citation_rate": mean([1.0 if g else 0.0 for g in grounded]),
        "key_fact_recall": mean([r["key_fact_recall"] for r in ins]),
        "abstention_recall": mean([1.0 if r["abstained"] else 0.0 for r in outs]),
        "false_abstention_rate": mean([1.0 if r["abstained"] else 0.0 for r in ins]),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "llm_calls_mean": mean([r["llm_calls"] for r in rows]),
        "input_tokens_mean": mean([r["input_tokens"] for r in rows]),
        "output_tokens_mean": mean([r["output_tokens"] for r in rows]),
        "cost_brl_per_question": mean([r["cost_brl"] for r in rows]),
        "cost_brl_per_1000_questions": 1000 * mean([r["cost_brl"] for r in rows]),
        "estimated": any(r["estimated"] for r in rows),
    }


def rescore(paths: list[Path]) -> int:
    """Recompute every row and the summary from the saved answers (citations are re-parsed)."""
    golden = {q["id"]: q for q in load_golden()}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for old in report["rows"]:
            run = dict(old)
            run["citations"] = [] if old["abstained"] else parse_citations(old["answer"])
            rows.append(score(golden[old["id"]], run))
        report["rows"] = rows
        report["summary"] = summarize(rows)
        report["rescored"] = datetime.now(UTC).isoformat(timespec="seconds")
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"rescored {path}")
    return 0


def main() -> int:
    load_dotenv()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("api", "claude-cli"), default=None)
    ap.add_argument("--embed", default=None)
    ap.add_argument("--mode", default="dense", choices=MODES)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-grade", action="store_true", help="skip the relevance grader")
    ap.add_argument("--ids", nargs="*", default=None, help="only these question ids")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--rescore",
        nargs="+",
        type=Path,
        default=None,
        help="re-score saved result files against the current golden set and citation parser (no LLM calls)",
    )
    args = ap.parse_args()
    if args.rescore:
        return rescore(args.rescore)

    questions = load_golden()
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]

    store = Store(args.embed)
    llm = make_llm(args.backend)
    if hasattr(llm, "calibrate"):
        print(f"claude-cli baseline input tokens: {llm.calibrate()}", flush=True)
    agent = build_agent(store, llm, k=args.k, mode=args.mode, grade=not args.no_grade)

    def run_one(q: dict) -> dict:
        start = time.perf_counter()
        run = summarize_run(agent.invoke({"question": q["question"]}))
        run["latency_s"] = time.perf_counter() - start
        row = score(q, run)
        print(f"{q['id']}: abstained={row['abstained']} cited={row['citations']}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, questions))

    summary = summarize(rows)
    report = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": rows and ("claude-cli" if rows[0]["estimated"] else "api"),
        "model": llm.model,
        "embedding": store.preset.model_name,
        "mode": args.mode,
        "k": args.k,
        "grader": not args.no_grade,
        "prompt_version": PROMPT_VERSION,
        "workers": args.workers,
        "usd_brl": usd_brl(),
        "cli_baseline_input_tokens": getattr(llm, "baseline_input_tokens", None),
        "summary": summary,
        "rows": rows,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
