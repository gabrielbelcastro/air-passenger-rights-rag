"""Corrective RAG agent in LangGraph: retrieve -> grade -> (generate | abstain).

The grader drops excerpts that do not help answer the question. When none survive, the
agent abstains instead of answering from the model's own memory: for a legal question, a
confident answer that is not grounded in the regulation is worse than "not found".
"""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from aprag.llm import LLM, Completion
from aprag.store import Hit

PROMPT_VERSION = "v3"
ABSTAIN_MESSAGE = "Não encontrei isso na Resolução ANAC nº 400/2016."
NOT_FOUND_TOKEN = "NAO_ENCONTRADO"  # still honoured if the model writes it
COVERAGE_LABEL = "COBERTURA"
_COVERAGE_RE = re.compile(rf"^\W*{COVERAGE_LABEL}\W*:\W*(sim|n[ãa]o)\b\W*$", re.IGNORECASE | re.MULTILINE)
_CITATION_RE = re.compile(r"Art\.?\s*(\d+(?:-[A-Z])?)", re.IGNORECASE)
_GRADE_RE = re.compile(r"RELEVANTES\s*:\s*(.+)", re.IGNORECASE)
_OTHER_LAW_RE = re.compile(r"[^.;()]{0,30}?\bd[ao]\s+(?:Lei|Decreto|C[óo]digo)\b", re.IGNORECASE)

GRADER_SYSTEM = (
    "Você faz a triagem de trechos de uma norma para um sistema de perguntas e respostas. "
    "Um trecho é relevante se contém informação que ajuda a responder a pergunta, mesmo que "
    "só em parte. Não responda a pergunta."
)

# Prompt history, measured on the 41-question golden set (evals/results/generation_cli_*.json):
#   v1 "if the excerpts do not answer, reply NAO_ENCONTRADO": refused 3 of 35 answerable questions,
#      2 of them with the right article in the excerpts.
#   v2 "answer with whatever the excerpts say": answered all 35, but also 2 of the 6 out-of-scope
#      questions, with neighbouring rules.
#   v3 (below) makes the coverage decision explicit, on its own line, before the answer.
ANSWER_SYSTEM = f"""Você responde perguntas sobre os direitos do passageiro aéreo no Brasil usando \
APENAS os trechos da Resolução ANAC nº 400/2016 fornecidos.

Primeira linha, sozinha: "{COVERAGE_LABEL}: sim" se algum trecho responde o ponto central da \
pergunta (a permissão, o direito, o prazo ou o valor que ela pede), mesmo que só em parte; \
"{COVERAGE_LABEL}: não" se os trechos só tratam de assuntos vizinhos. Com "não", pare aí.

Com "sim", escreva a resposta nas linhas seguintes:
- Em português, no máximo 5 frases. Comece pela resposta direta (sim, não, o prazo ou o valor) \
e depois diga as condições.
- Cite o artigo de cada afirmação no formato "Art. N" (por exemplo: "Art. 27", "Art. 25-A"). \
Cite só artigos cujos trechos foram fornecidos.
- Use somente o que está nos trechos. Não use conhecimento externo, outras leis ou o CDC.
- Se uma parte da pergunta não está nos trechos, diga isso em uma frase."""


class AgentState(TypedDict, total=False):
    question: str
    hits: list[Hit]
    relevant: list[Hit]
    answer: str
    citations: list[str]
    abstained: bool
    completions: list[Completion]


def format_excerpts(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, start=1))


def parse_grade(text: str, n: int) -> list[int]:
    """Parse 'RELEVANTES: 1, 3' (1-based) into 0-based indexes; 'nenhum' -> []."""
    match = _GRADE_RE.search(text)
    if not match:
        return []
    picked = []
    for token in re.findall(r"\d+", match.group(1)):
        idx = int(token) - 1
        if 0 <= idx < n and idx not in picked:
            picked.append(idx)
    return picked


def split_coverage(text: str) -> tuple[bool, str]:
    """Read the 'COBERTURA: sim|não' line and return (covered, answer without that line).

    No coverage line counts as covered, so a model that skips it still gets its answer through.
    """
    match = _COVERAGE_RE.search(text)
    if not match:
        return True, text.strip()
    covered = match.group(1).lower() == "sim"
    return covered, (text[: match.start()] + text[match.end() :]).strip()


def parse_citations(text: str) -> list[str]:
    """Articles of the Resolution cited in an answer ("Art. 27", "Art. 25-A"), in order.

    References to another statute quoted from the excerpts, such as
    'art. 302, III, "u", da Lei nº 7.565/1986', are not citations of the Resolution.
    """
    seen: list[str] = []
    for match in _CITATION_RE.finditer(text):
        if _OTHER_LAW_RE.match(text, match.end()):
            continue
        label = f"Art. {match.group(1).upper()}"
        if label not in seen:
            seen.append(label)
    return seen


def build_agent(retriever: Any, llm: LLM, k: int = 5, mode: str = "dense", grade: bool = True):
    """``retriever`` needs ``search(question, k=, mode=) -> list[Hit]`` (aprag.store.Store)."""

    def retrieve(state: AgentState) -> AgentState:
        return {"hits": retriever.search(state["question"], k=k, mode=mode), "completions": []}

    def grade_node(state: AgentState) -> AgentState:
        hits = state["hits"]
        if not grade or not hits:
            return {"relevant": hits}
        prompt = (
            f"Pergunta: {state['question']}\n\nTrechos:\n{format_excerpts(hits)}\n\n"
            "Quais trechos são relevantes? Responda em uma única linha, no formato "
            "'RELEVANTES: 1, 3' ou 'RELEVANTES: nenhum'."
        )
        out = llm.complete(GRADER_SYSTEM, prompt, max_tokens=512)
        keep = parse_grade(out.text, len(hits))
        return {"relevant": [hits[i] for i in keep], "completions": state["completions"] + [out]}

    def route(state: AgentState) -> str:
        return "generate" if state["relevant"] else "abstain"

    def generate(state: AgentState) -> AgentState:
        prompt = (
            f"Trechos da Resolução ANAC nº 400/2016:\n\n{format_excerpts(state['relevant'])}\n\n"
            f"Pergunta: {state['question']}"
        )
        out = llm.complete(ANSWER_SYSTEM, prompt, max_tokens=1024)
        covered, text = split_coverage(out.text)
        completions = state["completions"] + [out]
        if not covered or not text or NOT_FOUND_TOKEN in text:
            return {"answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True, "completions": completions}
        return {
            "answer": text,
            "citations": parse_citations(text),
            "abstained": False,
            "completions": completions,
        }

    def abstain(state: AgentState) -> AgentState:
        return {"answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade_node)
    graph.add_node("generate", generate)
    graph.add_node("abstain", abstain)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route, {"generate": "generate", "abstain": "abstain"})
    graph.add_edge("generate", END)
    graph.add_edge("abstain", END)
    return graph.compile()


def summarize_run(state: AgentState) -> dict[str, Any]:
    """Flatten a finished run into JSON-friendly fields (used by the CLI and the evals)."""
    comps = state.get("completions", [])
    return {
        "answer": state.get("answer", ""),
        "citations": state.get("citations", []),
        "abstained": state.get("abstained", False),
        "retrieved": [h.chunk_id for h in state.get("hits", [])],
        "kept": [h.chunk_id for h in state.get("relevant", [])],
        "llm_calls": len(comps),
        "input_tokens": sum(c.input_tokens for c in comps),
        "output_tokens": sum(c.output_tokens for c in comps),
        "llm_latency_s": sum(c.latency_s for c in comps),
        "cost_usd": sum(c.cost_usd for c in comps),
        "cost_brl": sum(c.cost_brl for c in comps),
        "estimated": any(c.estimated for c in comps),
        "completions": [{k: v for k, v in asdict(c).items() if k != "text"} for c in comps],
    }
