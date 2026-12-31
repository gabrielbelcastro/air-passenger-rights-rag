"""Download the official compiled text of ANAC Resolution 400/2016 and store the body.

Usage:
    uv run python scripts/fetch_corpus.py              # download from ANAC
    uv run python scripts/fetch_corpus.py --html f.html  # parse a saved copy

Writes src/aprag/data/res400_compilado.txt (one paragraph per line) and prints the
SHA-256 of the raw HTML so src/aprag/data/SOURCE.md can record exactly what was used.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import urllib.request
from pathlib import Path

from aprag.corpus import CORPUS_PATH, extract_paragraphs

URL = (
    "https://www.anac.gov.br/assuntos/legislacao/legislacao-1/resolucoes/"
    "resolucoes-2016/resolucao-no-400-13-12-2016"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", type=Path, help="parse a saved HTML file instead of downloading")
    args = ap.parse_args()

    if args.html:
        raw = args.html.read_bytes()
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (aprag corpus fetch)"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()

    html = raw.decode("utf-8")
    modified = re.search(r'documentModified">\s*<span>[^<]*</span>\s*([\d/]+\s*\d+h\d+)', html)
    paragraphs = extract_paragraphs(html)
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CORPUS_PATH.write_text("\n".join(paragraphs) + "\n", encoding="utf-8", newline="\n")
    print(f"paragraphs: {len(paragraphs)}")
    print(f"html sha256: {hashlib.sha256(raw).hexdigest()}")
    print(f"page 'última modificação': {modified.group(1) if modified else 'not found'}")
    print(f"written: {CORPUS_PATH}")


if __name__ == "__main__":
    main()
