"""Command line: ``aprag ingest | search | ask``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from aprag.embeddings import PRESETS


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader (KEY=VALUE lines); real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="aprag", description=__doc__)
    parser.add_argument("--embed", choices=sorted(PRESETS), default=None, help="embedding preset")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="(re)build the pgvector table from the packaged regulation text")

    p_search = sub.add_parser("search", help="retrieval only, no LLM")
    p_search.add_argument("question")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--mode", default="dense", choices=("dense", "hybrid_lib", "hybrid_or"))

    p_ask = sub.add_parser("ask", help="run the agent")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=5)
    p_ask.add_argument("--mode", default="dense", choices=("dense", "hybrid_lib", "hybrid_or"))
    p_ask.add_argument("--backend", choices=("api", "claude-cli"), default=None)
    p_ask.add_argument("--json", action="store_true", help="print the full run as JSON")

    args = parser.parse_args(argv)

    from aprag.store import Store

    store = Store(args.embed)
    if args.cmd == "ingest":
        n = store.ingest()
        print(f"ingested {n} chunks into {store.table} ({store.preset.model_name})")
        return 0
    if args.cmd == "search":
        for hit in store.search(args.question, k=args.k, mode=args.mode):
            print(f"{hit.score:.4f}  {hit.chunk_id}")
        return 0

    from aprag.agent import build_agent, summarize_run
    from aprag.llm import make_llm

    agent = build_agent(store, make_llm(args.backend), k=args.k, mode=args.mode)
    run = summarize_run(agent.invoke({"question": args.question}))
    if args.json:
        print(json.dumps(run, ensure_ascii=False, indent=2))
    else:
        print(run["answer"])
        note = " (estimated)" if run["estimated"] else ""
        print(
            f"\n[{run['llm_calls']} LLM calls | {run['input_tokens']} in / {run['output_tokens']} out tokens"
            f" | R$ {run['cost_brl']:.5f}{note} | kept {run['kept']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
