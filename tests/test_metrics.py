import math

from aprag.metrics import (
    article_of,
    hit_at_k,
    key_fact_recall,
    load_golden,
    normalize_citation,
    percentile,
    reciprocal_rank,
)


def test_article_of_and_citation_normalization_agree():
    assert article_of("art-25-a#2") == "25-A"
    assert article_of("art-7#1") == "7"
    assert article_of("anexo#1") == "Anexo"
    assert normalize_citation("Art. 25-A") == "25-A"


def test_hit_at_k_and_mrr():
    retrieved = ["art-12#1", "art-21#1", "art-27#2"]
    assert hit_at_k(retrieved, ["27"], 2) == 0.0
    assert hit_at_k(retrieved, ["27"], 3) == 1.0
    assert reciprocal_rank(retrieved, ["21", "27"]) == 0.5
    assert reciprocal_rank(retrieved, ["99"]) == 0.0


def test_key_fact_recall_ignores_accents_and_accepts_alternatives():
    answer = "O reembolso e feito em ate SETE DIAS, sem onus."
    facts = [["7 dias", "sete dias"], ["sem ônus"], ["integral"]]
    assert key_fact_recall(answer, facts) == 2 / 3
    assert key_fact_recall("qualquer", []) == 1.0


def test_percentile_nearest_rank():
    assert percentile([3.0, 1.0, 2.0, 4.0], 50) == 2.0
    assert percentile([3.0, 1.0, 2.0, 4.0], 95) == 4.0
    assert math.isnan(percentile([], 50))


def test_golden_set_is_well_formed():
    golden = load_golden()
    ids = [q["id"] for q in golden]
    assert len(ids) == len(set(ids))
    for q in golden:
        if q["should_abstain"]:
            assert not q["expected_articles"]
        else:
            assert q["expected_articles"] and q["key_facts"]
            assert all(isinstance(alts, list) and alts for alts in q["key_facts"])
