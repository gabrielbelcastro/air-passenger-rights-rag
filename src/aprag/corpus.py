"""Parse ANAC Resolution 400/2016 into articles and retrieval chunks.

The source is the official compiled text published by ANAC (see data/SOURCE.md).
Brazilian official acts are public domain (Lei 9.610/98, art. 8, IV).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup

CORPUS_PATH = Path(__file__).resolve().parents[2] / "data" / "res400_compilado.txt"
SOURCE_NAME = "Resolução ANAC nº 400/2016"

_ARTICLE_RE = re.compile(r"^Art\.\s*(\d+(?:-[A-Z])?)\s*[º°o]?\.?\s*(.*)$")
_CHAPTER_RE = re.compile(r"^CAP[ÍI]TULO\s+[IVXLC]+$")
_SECTION_RE = re.compile(r"^(?:Sub)?[Ss]e[çc][ãa]o\s+[IVXLC]+$")
# A new "unit" inside an article: a paragraph (§ 1º) or "Parágrafo único".
_UNIT_START_RE = re.compile(r"^(§\s*\d+|Parágrafo único)")
# Amendment notes such as "(Redação dada pela Resolução nº 813, de 23.09.2026)". They matter to
# the reader (what changed and when) but repeat on almost every line of amended articles and
# drown the meaning in the embedding, so they are stripped from the embedded text only.
_AMEND_NOTE_RE = re.compile(
    r"\s*\((?:Redação dada|Incluíd[oa]|Transformad[oa]|Renumerad[oa])[^)]*\)", re.IGNORECASE
)
_REVOKED_NOTE_RE = re.compile(r"\(Revogad[oa][^)]*\)", re.IGNORECASE)


def strip_amendment_notes(text: str) -> str:
    return _REVOKED_NOTE_RE.sub("(revogado)", _AMEND_NOTE_RE.sub("", text))


@dataclass
class Article:
    number: str  # "1", "25-A", "Anexo"
    chapter: str
    section: str
    lines: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return "Anexo" if self.number == "Anexo" else f"Art. {self.number}"

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class Chunk:
    chunk_id: str
    article: str
    chapter: str
    section: str
    text: str  # header + body: stored, shown to the LLM and full-text indexed

    @property
    def embed_text(self) -> str:
        """What gets embedded: the same text without the amendment notes."""
        return strip_amendment_notes(self.text)


def extract_paragraphs(html: str) -> list[str]:
    """Return the non-empty paragraphs of the resolution body, whitespace-normalized."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("div.norma-corpo")
    if body is None:
        raise ValueError("div.norma-corpo not found: the page layout changed")
    out: list[str] = []
    for p in body.find_all("p"):
        text = " ".join(p.get_text(" ", strip=True).split())
        text = re.sub(r"\s+([,.;:)])", r"\1", text).replace("( ", "(")
        if not text or set(text) <= {"_", "\xa0", " "}:
            continue
        out.append(text)
    return out


def load_paragraphs(path: Path = CORPUS_PATH) -> list[str]:
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def parse_articles(paragraphs: list[str]) -> list[Article]:
    """Group paragraphs into articles, tracking chapter and section headings."""
    articles: list[Article] = []
    chapter = section = ""
    current: Article | None = None
    pending: str | None = None  # "chapter" or "section": next line is its title
    in_annex = False

    for line in paragraphs:
        if pending:
            title = line.strip().capitalize() if line.isupper() else line.strip()
            if pending == "chapter":
                chapter, section = title, ""
            else:
                section = title
            pending = None
            continue
        if _CHAPTER_RE.match(line):
            pending = "chapter"
            continue
        if _SECTION_RE.match(line):
            pending = "section"
            continue
        if line.upper().startswith("ANEXO"):
            in_annex = True
            current = Article("Anexo", "Anexo", "Valores de multas", [line])
            articles.append(current)
            continue
        if in_annex:
            if line.startswith(("Publicado no", "Retificada no")):
                continue
            current.lines.append(line)
            continue
        m = _ARTICLE_RE.match(line)
        if m:
            current = Article(m.group(1), chapter, section, [line])
            articles.append(current)
            continue
        if current is None:
            continue  # preamble before Art. 1
        if line.isupper():
            continue  # signature block (name in capitals)
        if line == "Diretor-Presidente":
            continue
        current.lines.append(line)
    return articles


def _units(article: Article) -> list[list[str]]:
    """Split an article into units: caput (+ incisos), then each paragraph (+ incisos)."""
    units: list[list[str]] = []
    for line in article.lines:
        if not units or _UNIT_START_RE.match(line):
            units.append([line])
        else:
            units[-1].append(line)
    return units


def _header(article: Article, part: int, parts: int) -> str:
    where = " | ".join(x for x in (article.chapter, article.section) if x)
    cont = f" (parte {part}/{parts})" if parts > 1 else ""
    return f"{SOURCE_NAME}, {article.label}{cont} | {where}".rstrip(" |")


def chunk_article(article: Article, max_chars: int = 700) -> list[Chunk]:
    """Pack units into chunks of at most ~max_chars body characters.

    The caput is repeated at the top of every continuation chunk so a paragraph
    never loses the sentence it qualifies. A single unit longer than max_chars
    is split line by line.
    """
    units = _units(article)
    caput = units[0][0]
    bodies: list[list[str]] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            bodies.append(current.copy())
            current.clear()

    short_caput = caput if len(caput) <= max_chars // 2 else caput[: max_chars // 2] + "…"
    for unit in units:
        # Start a new chunk at a unit boundary when the whole unit does not fit.
        unit_size = sum(len(x) + 1 for x in unit)
        if current and sum(len(x) + 1 for x in current) + unit_size > max_chars:
            flush()
            current.append(short_caput)
        for line in unit:
            size = sum(len(x) + 1 for x in current) + len(line)
            if len(current) > 1 and size > max_chars:
                flush()
                current.append(short_caput)
            current.append(line)
    flush()

    chunks: list[Chunk] = []
    for i, body in enumerate(bodies, start=1):
        text = _header(article, i, len(bodies)) + "\n" + "\n".join(body)
        chunks.append(
            Chunk(
                chunk_id=f"{article.label.lower().replace('. ', '-')}#{i}",
                article=article.number,
                chapter=article.chapter,
                section=article.section,
                text=text,
            )
        )
    return chunks


def build_chunks(paragraphs: list[str] | None = None, max_chars: int = 700) -> list[Chunk]:
    articles = parse_articles(paragraphs if paragraphs is not None else load_paragraphs())
    return [c for a in articles for c in chunk_article(a, max_chars=max_chars)]
