"""Integration tests against a real pgvector (``docker compose up -d``). Skipped without DATABASE_URL.

Uses the small MiniLM preset so the test stays fast; the evals use the default preset.
"""

import os

import psycopg
import pytest

from aprag.corpus import build_chunks

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="DATABASE_URL not set"),
]

NATURAL_QUESTION = "Meu voo atrasou 3 horas. A companhia tem que me dar comida?"


@pytest.fixture(scope="module")
def store():
    from aprag.store import Store

    s = Store("minilm")
    s.ingest()
    return s


def test_ingest_loads_every_chunk_and_is_idempotent(store):
    assert store.count() == len(build_chunks())
    store.ingest()
    assert store.count() == len(build_chunks())


def test_dense_search_finds_the_right_article(store):
    hits = store.search("bagagem de mão dez quilos", k=3, mode="dense")
    assert any(h.article == "14" for h in hits)


def test_library_full_text_ands_every_word_and_finds_nothing(store):
    # plainto_tsquery requires every lexeme: a natural-language question matches no chunk.
    assert store.sparse(NATURAL_QUESTION, operator="and") == []
    assert len(store.sparse(NATURAL_QUESTION, operator="or")) > 0


def test_search_survives_a_database_restart(store):
    """A restart closes every open connection. The pool must notice instead of handing out a dead one."""
    assert store.search(NATURAL_QUESTION, k=1)  # leaves an open connection in the pool
    with psycopg.connect(os.environ["DATABASE_URL"].replace("+psycopg", "", 1)) as conn:
        closed = conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = current_database() AND pid <> pg_backend_pid() "
            "AND backend_type = 'client backend'"
        ).fetchall()
    assert closed, "no pooled connection was open, so this test would prove nothing"
    assert store.search(NATURAL_QUESTION, k=1)


def test_all_modes_return_k_hits(store):
    for mode in ("dense", "hybrid_lib", "hybrid_or"):
        assert len(store.search(NATURAL_QUESTION, k=4, mode=mode)) == 4


def test_upstream_hybrid_search_writes_the_query_into_the_shared_config(store):
    """Documents langchain-postgres 0.0.19 behaviour that Store.search works around.

    asimilarity_search sets ``hybrid_search_config.fts_query = query`` on the config it
    receives when that field is empty. With a store-level config, the first question's
    keywords then stick for every later question.
    """
    from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion

    shared = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.portuguese",
        fusion_function=reciprocal_rank_fusion,
    )
    store.vectorstore.similarity_search("bagagem de mão", k=2, hybrid_search_config=shared)
    assert shared.fts_query == "bagagem de mão"
    store.vectorstore.similarity_search("reembolso", k=2, hybrid_search_config=shared)
    assert shared.fts_query == "bagagem de mão"  # stale: the second question was ignored
