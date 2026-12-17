"""Graph routing with a fake retriever and a scripted fake LLM (no network, no database)."""

from aprag.agent import (
    ABSTAIN_MESSAGE,
    build_agent,
    parse_citations,
    parse_grade,
    split_coverage,
    summarize_run,
)
from aprag.llm import Completion
from aprag.store import Hit

HITS = [
    Hit("art-27#1", "27", "Art. 27 ... alimentação ... 2 (duas) horas", 0.1),
    Hit("art-14#1", "14", "Art. 14 ... 10 (dez) quilos", 0.2),
]


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, question, k=5, mode="dense"):
        return self.hits[:k]


class ScriptedLLM:
    model = "claude-haiku-5-5"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, prompt, max_tokens=1024):
        self.calls.append((system, prompt))
        return Completion(self.replies.pop(0), 100, 20, 0.01, self.model, "fake")


def run(retriever, llm, **kw):
    return summarize_run(build_agent(retriever, llm, **kw).invoke({"question": "Tenho direito a comida?"}))


def test_relevant_excerpts_lead_to_a_cited_answer():
    llm = ScriptedLLM("RELEVANTES: 1", "Sim, após 2 horas de espera (Art. 27).")
    out = run(FakeRetriever(HITS), llm)
    assert out["abstained"] is False
    assert out["citations"] == ["Art. 27"]
    assert out["kept"] == ["art-27#1"]
    assert out["llm_calls"] == 2
    # Only the kept excerpt reaches the answer prompt.
    assert "Art. 27" in llm.calls[1][1] and "Art. 14" not in llm.calls[1][1]


def test_grader_rejecting_everything_abstains_without_a_second_call():
    llm = ScriptedLLM("RELEVANTES: nenhum")
    out = run(FakeRetriever(HITS), llm)
    assert out["abstained"] is True
    assert out["answer"] == ABSTAIN_MESSAGE
    assert out["llm_calls"] == 1


def test_model_saying_not_found_becomes_an_abstention():
    llm = ScriptedLLM("RELEVANTES: 1, 2", "NAO_ENCONTRADO")
    out = run(FakeRetriever(HITS), llm)
    assert out["abstained"] is True
    assert out["citations"] == []


def test_coverage_line_is_stripped_from_the_answer():
    llm = ScriptedLLM("RELEVANTES: 1", "COBERTURA: sim\nSim, após 2 horas (Art. 27).")
    out = run(FakeRetriever(HITS), llm)
    assert out["answer"] == "Sim, após 2 horas (Art. 27)."
    assert out["citations"] == ["Art. 27"]


def test_coverage_no_becomes_an_abstention():
    llm = ScriptedLLM("RELEVANTES: 1", "**COBERTURA: não**")
    out = run(FakeRetriever(HITS), llm)
    assert out["abstained"] is True
    assert out["answer"] == ABSTAIN_MESSAGE


def test_split_coverage():
    assert split_coverage("COBERTURA: Não") == (False, "")
    assert split_coverage("cobertura: sim\n\nPode (Art. 19).") == (True, "Pode (Art. 19).")
    assert split_coverage("Pode (Art. 19).") == (True, "Pode (Art. 19).")


def test_no_hits_abstains_without_calling_the_llm():
    llm = ScriptedLLM()
    out = run(FakeRetriever([]), llm)
    assert out["abstained"] is True
    assert llm.calls == []


def test_grader_can_be_switched_off():
    llm = ScriptedLLM("Até 10 quilos (Art. 14).")
    out = run(FakeRetriever(HITS), llm, grade=False)
    assert out["kept"] == ["art-27#1", "art-14#1"]
    assert out["llm_calls"] == 1


def test_parse_grade():
    assert parse_grade("RELEVANTES: 2, 1, 2", 3) == [1, 0]
    assert parse_grade("relevantes: nenhum", 3) == []
    assert parse_grade("RELEVANTES: 7", 3) == []
    assert parse_grade("sem formato", 3) == []


def test_parse_citations():
    text = "Conforme o Art. 27 e o art. 25-a, e de novo o Art. 27."
    assert parse_citations(text) == ["Art. 27", "Art. 25-A"]


def test_parse_citations_skips_other_statutes():
    text = 'Infração do art. 302, III, "u", da Lei nº 7.565/1986, com multa do Anexo (Art. 43).'
    assert parse_citations(text) == ["Art. 43"]
