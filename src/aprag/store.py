"""pgvector store (langchain-postgres v2) and the three retrieval modes compared in the evals.

Modes
-----
dense       cosine similarity on the embedding column only.
hybrid_lib  the library's hybrid search (dense + Postgres full-text, fused with RRF).
            A fresh config is passed on every call: the library writes the query into the
            config it receives (``fts_query``), so a shared config would reuse the first
            question's keywords for every later question.
hybrid_or   same fusion, but the full-text side ORs the query lexemes instead of the
            library's ``plainto_tsquery`` (which ANDs every word and so returns nothing
            for most natural-language questions).
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from langchain_core.documents import Document
from langchain_postgres import Column, PGEngine, PGVectorStore
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion

from aprag.corpus import Chunk, build_chunks
from aprag.embeddings import EmbeddingPreset, FastEmbedEmbeddings, get_preset

MODES = ("dense", "hybrid_lib", "hybrid_or")
TSV_LANG = "pg_catalog.portuguese"
TSV_COLUMN = "content_tsv"
METADATA_COLUMNS = ("chunk_id", "article", "chapter", "section")
RRF_K = 60
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/gabrielbelcastro/air-passenger-rights-rag")

if sys.platform == "win32":
    # psycopg's async driver cannot run on the default Proactor loop; PGEngine creates its
    # own background loop from the active policy, so the policy has to be set first.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    return url


def _sync_url(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def table_name(preset: EmbeddingPreset) -> str:
    return f"res400_{preset.key}"


def chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def _base_hybrid_config() -> HybridSearchConfig:
    return HybridSearchConfig(
        tsv_column=TSV_COLUMN,
        tsv_lang=TSV_LANG,
        fusion_function=reciprocal_rank_fusion,
        fusion_function_parameters={"rrf_k": RRF_K},
    )


@dataclass
class Hit:
    chunk_id: str
    article: str
    text: str
    score: float


def _hit(doc: Document, score: float) -> Hit:
    return Hit(
        chunk_id=doc.metadata["chunk_id"],
        article=doc.metadata["article"],
        text=doc.page_content,
        score=float(score),
    )


class Store:
    """One pgvector table per embedding preset (dimensions differ between models)."""

    def __init__(self, preset: EmbeddingPreset | str | None = None, url: str | None = None) -> None:
        self.preset = preset if isinstance(preset, EmbeddingPreset) else get_preset(preset)
        self.url = url or database_url()
        self.table = table_name(self.preset)
        # pre_ping tests a pooled connection before use, so a database restart costs a reconnect
        # instead of a failed question.
        self.engine = PGEngine.from_connection_string(url=self.url, pool_pre_ping=True)
        self._embeddings: FastEmbedEmbeddings | None = None
        self._vs: PGVectorStore | None = None

    @property
    def embeddings(self) -> FastEmbedEmbeddings:
        if self._embeddings is None:
            self._embeddings = FastEmbedEmbeddings(self.preset)
        return self._embeddings

    @property
    def vectorstore(self) -> PGVectorStore:
        if self._vs is None:
            self._vs = PGVectorStore.create_sync(
                engine=self.engine,
                embedding_service=self.embeddings,
                table_name=self.table,
                metadata_columns=list(METADATA_COLUMNS),
                hybrid_search_config=_base_hybrid_config(),
            )
        return self._vs

    # ------------------------------------------------------------------ ingest
    def ingest(self, chunks: Sequence[Chunk] | None = None, clean: bool = True) -> int:
        """Recreate the table and load every chunk. Idempotent: ids are derived from chunk ids.

        ``clean`` embeds ``Chunk.embed_text`` (amendment notes stripped) while the stored,
        full-text-indexed content keeps the notes. ``clean=False`` embeds the raw text.
        """
        chunks = list(chunks) if chunks is not None else build_chunks()
        self.engine.init_vectorstore_table(
            table_name=self.table,
            vector_size=self.preset.dim,
            metadata_columns=[Column(name, "TEXT") for name in METADATA_COLUMNS],
            overwrite_existing=True,
            hybrid_search_config=_base_hybrid_config(),
        )
        self._vs = None
        docs = [
            Document(
                page_content=c.text,
                metadata={
                    "chunk_id": c.chunk_id,
                    "article": c.article,
                    "chapter": c.chapter,
                    "section": c.section,
                },
            )
            for c in chunks
        ]
        vectors = self.embeddings.embed_documents([c.embed_text if clean else c.text for c in chunks])
        self.vectorstore.add_embeddings(
            texts=[d.page_content for d in docs],
            embeddings=vectors,
            metadatas=[d.metadata for d in docs],
            ids=[chunk_uuid(c.chunk_id) for c in chunks],
        )
        return len(docs)

    def count(self) -> int:
        with psycopg.connect(_sync_url(self.url)) as conn:
            row = conn.execute(f'SELECT count(*) FROM "{self.table}"').fetchone()
        return int(row[0]) if row else 0

    # --------------------------------------------------------------- retrieval
    def search(self, query: str, k: int = 5, mode: str = "dense", pool: int = 20) -> list[Hit]:
        if mode == "dense":
            return self._dense(query, k)
        if mode == "hybrid_lib":
            cfg = dataclasses.replace(
                _base_hybrid_config(),
                fts_query=query,
                fusion_function_parameters={"rrf_k": RRF_K, "fetch_top_k": k},
                primary_top_k=pool,
                secondary_top_k=pool,
            )
            pairs = self.vectorstore.similarity_search_with_score(query, k=k, hybrid_search_config=cfg)
            return [_hit(d, s) for d, s in pairs]
        if mode == "hybrid_or":
            dense = self._dense(query, pool)
            sparse = self.sparse(query, limit=pool, operator="or")
            return rrf_fuse(dense, sparse, k)
        raise ValueError(f"unknown mode {mode!r}; choose one of {MODES}")

    def _dense(self, query: str, k: int) -> list[Hit]:
        pairs = self.vectorstore.similarity_search_with_score(query, k=k, hybrid_search_config=None)
        return [_hit(d, s) for d, s in pairs]

    def sparse(self, query: str, limit: int = 20, operator: str = "or") -> list[Hit]:
        """Full-text side only. ``and`` reproduces the library's plainto_tsquery."""
        if operator == "and":
            tsq = "plainto_tsquery(%(lang)s::regconfig, %(q)s)"
        elif operator == "or":
            tsq = (
                "to_tsquery(%(lang)s::regconfig, "
                "replace(plainto_tsquery(%(lang)s::regconfig, %(q)s)::text, ' & ', ' | '))"
            )
        else:
            raise ValueError("operator must be 'and' or 'or'")
        sql = (
            f'SELECT chunk_id, article, content, ts_rank_cd("{TSV_COLUMN}", q) AS rank '
            f'FROM "{self.table}", {tsq} AS q '
            f'WHERE "{TSV_COLUMN}" @@ q ORDER BY rank DESC LIMIT %(limit)s'
        )
        with psycopg.connect(_sync_url(self.url)) as conn:
            rows = conn.execute(sql, {"lang": TSV_LANG, "q": query, "limit": limit}).fetchall()
        return [Hit(chunk_id=r[0], article=r[1], text=r[2], score=float(r[3])) for r in rows]


def rrf_fuse(dense: Sequence[Hit], sparse: Sequence[Hit], k: int, rrf_k: int = RRF_K) -> list[Hit]:
    """Reciprocal Rank Fusion on chunk ids; each list must already be ranked best-first."""
    scores: dict[str, float] = {}
    by_id: dict[str, Hit] = {}
    for ranked in (dense, sparse):
        for rank, hit in enumerate(ranked):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rank + 1 + rrf_k)
            by_id.setdefault(hit.chunk_id, hit)
    order = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:k]
    return [dataclasses.replace(by_id[cid], score=scores[cid]) for cid in order]
