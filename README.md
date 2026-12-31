# air-passenger-rights-rag

A corrective RAG agent that answers questions about Brazil's air passenger rights
regulation (**ANAC Resolução nº 400/2016**, compiled text with the 2026 amendments),
cites the article it relied on, and refuses when the regulation does not say.
Built with LangGraph, pgvector and Claude Haiku 5.5, and measured with a 41-question
golden set: retrieval runs in CI on every push.

> 🇧🇷 [Resumo em português](#resumo-em-português) no fim da página.

## Results

| | |
|---|---|
| answered, of the 35 questions the regulation covers | **33** (94%) |
| answers citing an expected article | **33 of 33** |
| answers citing only articles the agent was given | **33 of 33** |
| out-of-scope questions refused | **6 of 6** |
| expected article in the top 5 retrieved (EmbeddingGemma, dense) | **34 of 35** (hit@5 0.97) |
| cost per 1,000 questions, Haiku 5.5 list prices (estimated, see below) | **R$ 2.79** (US$ 0.51) |
| latency per question, p50 / p95 (upper bound, see below) | 7.7 s / 13.5 s |

Prompt v3, `claude-haiku-5-5` at effort `low`, top-5 dense retrieval, grader on.
US$ 1 = R$ 5.51 (`APRAG_USD_BRL`).

All numbers below come from `evals/results/*.json` in this repository and can be reproduced
with the commands in [Evals](#evals).

## How it works

```mermaid
flowchart LR
    Q([question]) --> R[retrieve<br/>pgvector top-5<br/>EmbeddingGemma]
    R --> G{grade<br/>Haiku keeps the<br/>relevant excerpts}
    G -- none --> X([abstain])
    G -- some --> W[generate<br/>answer citing Art. N<br/>from those excerpts only]
    W -- "COBERTURA: não" --> X
    W --> A([answer + citations])
```

| piece | choice | why |
|---|---|---|
| corpus | [official compiled text](src/aprag/data/SOURCE.md) of Res. 400/2016, 50 articles + annex | public domain (Lei 9.610/98, art. 8º, IV), changed twice in 2026 |
| chunking | by article; long articles split at § / item boundaries, caput repeated in every part | a paragraph never loses the sentence it qualifies; 74 chunks |
| embeddings | `google/embeddinggemma-300m` via FastEmbed (ONNX, CPU) | 2048-token window; MiniLM's 128-token window cuts 48 of the 74 chunks, and it scored hit@5 0.77 vs 0.97 |
| store | PostgreSQL 17 + pgvector, `langchain-postgres` v2 | one table per embedding model; full-text column kept for the hybrid experiments |
| agent | LangGraph `StateGraph`: retrieve → grade → generate / abstain | one grading call filters noise and gives a cheap refusal path |
| LLM | `claude-haiku-5-5`, effort `low` | short, grounded answers; US$ 0.10 / 0.50 per 1M tokens |

Amendment notes such as "(Redação dada pela Resolução nº 813…)" are stripped from the
**embedded** text only (they repeat on almost every line of amended articles); the stored text,
shown to the model and full-text indexed, keeps them. That lifted Gemma hit@5 from 0.94 to 0.97.

## Quickstart

Requires Docker, [uv](https://docs.astral.sh/uv/) and Claude API access.

```bash
docker compose up -d                 # pgvector on 127.0.0.1:5433
uv sync
cp .env.example .env
uv run aprag ingest                  # first run downloads EmbeddingGemma (~1.2 GB)
uv run aprag search "bagagem de mão até quantos quilos?"
uv run aprag ask "Meu voo atrasou 5 horas. A companhia tem que pagar hotel?"
```

Credentials for `aprag ask`: `ant auth login` (Claude Console sign-in, picked up by the
Anthropic SDK) or `ANTHROPIC_API_KEY` in `.env`. `aprag ask --json` prints the whole run:
retrieved and kept chunks, tokens, latency and cost in R$.

Tracing: set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` to send
LangGraph traces to LangSmith (optional; not exercised by the evals here).

## Evals

`evals/golden.jsonl` holds 41 questions written in plain Portuguese, the way a passenger asks:
35 the regulation answers (each with the expected article numbers and the key facts an answer
must contain) and 6 it does not (EU rules, passports, airport fees…), which must be refused.

### Retrieval (35 in-scope questions)

```bash
uv run python evals/run_retrieval.py --embed gemma minilm --ingest --out evals/results/retrieval.json
```

| embedding | mode | hit@3 | hit@5 | hit@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| **EmbeddingGemma 300m** | **dense** | **0.91** | **0.97** | **1.00** | **0.86** | 40 |
| EmbeddingGemma 300m | hybrid (library) | 0.91 | 0.97 | 1.00 | 0.86 | 42 |
| EmbeddingGemma 300m | hybrid (OR full-text + RRF) | 0.86 | 0.89 | 0.94 | 0.79 | 64 |
| MiniLM-L12 multilingual | dense | 0.57 | 0.77 | 0.89 | 0.56 | 15 |
| MiniLM-L12 multilingual | hybrid (library) | 0.57 | 0.77 | 0.89 | 0.56 | 22 |
| MiniLM-L12 multilingual | hybrid (OR full-text + RRF) | 0.80 | 0.86 | 0.89 | 0.66 | 41 |

hit@k counts a question as found when any chunk of an expected article is in the top k.
Latency is embedding plus query on a desktop CPU, after one untimed query per mode; the CI job fails if Gemma dense hit@5 drops below 0.90.
Ablation with amendment notes left in the embedded text: `evals/results/retrieval_raw.json`.

### Generation (41 questions)

```bash
uv run python evals/run_generation.py --backend api --out evals/results/generation_api.json
```

Three versions of the answer prompt, all scored against the same final golden set
(`evals/results/generation_cli_prompt_v*.json`):

| | v1 | v2 | **v3 (default)** |
|---|---|---|---|
| in-scope questions answered | 32/35 | **35/35** | 33/35 |
| answers citing an expected article | **100%** | 97% | **100%** |
| answers citing only the articles given (grounded) | **100%** | 94% | **100%** |
| key-fact recall (in-scope) | 0.89 | **0.93** | 0.91 |
| out-of-scope refused | **6/6** | 4/6 | **6/6** |
| latency p50 / p95 (s) | 15.7 / 23.5 | 8.2 / 11.5 | 7.7 / 13.5 |
| R$ per 1,000 questions (est.) | 2.44 | 2.64 | 2.79 |

- **v1** told the model to write `NAO_ENCONTRADO` when the excerpts did not answer. It refused 3
  answerable questions: one retrieval miss (q13), and two where the right article had been kept
  (q14, q35), which flipped between answering and refusing on reruns.
- **v2** told it to answer with whatever the excerpts said. It answered everything, including two
  questions the regulation does not cover (power banks on board, an airport fee), and it cited
  articles that the excerpts only mention by number.
- **v3** makes the model decide first, on a line of its own, `COBERTURA: sim` or `COBERTURA: não`
  (does any excerpt answer the core point?), and cite only articles it was given. Refusals went
  back to 6/6 and grounding to 100%; two false refusals remain (see [Limitations](#limitations)).

How it was measured. These runs used the `claude` CLI on a subscription (`--backend claude-cli`),
not the API. The CLI adds a fixed prompt of its own to every call; that baseline (11,439 input
tokens) was measured and subtracted, and cost is computed at API list prices, so it is an
estimate. Latency includes the CLI start-up, so it is an upper bound; it also varied between
runs (v1 was slower on 39 of 41 questions, with the same model and similar inputs). `--backend api` uses
the Anthropic SDK and records the real usage; the manual CI job `generation` runs it when the
repository has an `ANTHROPIC_API_KEY` secret.

Scoring: a citation is any "Art. N" in the answer, except articles of other laws ("art. 302 …
da Lei nº 7.565"). Key facts are short phrases from the regulation, matched without accents,
with alternatives. During development two golden entries were widened after reading the
regulation (q27 also accepts Art. 4, whose § 2 states the same opt-in rule as Art. 5; q32
accepts "sem necessidade de pernoite"), and every run above was rescored with
`evals/run_generation.py --rescore`.

## Two findings about `langchain-postgres` 0.0.19 hybrid search

Both were confirmed in the installed source and are covered by `tests/test_store_db.py`.

1. **The full-text side ANDs every word, so on natural questions it returns nothing.**
   The library builds the keyword query with `plainto_tsquery`, which requires every lexeme of
   the question in the same chunk. For all 35 golden questions the keyword side was empty
   (35/35), so "hybrid" results were identical to dense. Rewriting the query as OR
   (`plainto_tsquery(...)::text` with `&` → `|`) and fusing with Reciprocal Rank Fusion gives
   0/35 empty: it lifts the weak embedding (MiniLM hit@5 0.77 → 0.86) but pulls the strong one
   down (Gemma 0.97 → 0.89), so the default here is dense.
2. **A search writes the question into the config object it was given.**
   `asimilarity_search` sets `hybrid_search_config.fts_query = query` when that field is empty,
   and the fusion step stores `fetch_top_k` in the shared parameters dict. With a config attached
   to the store, the first question's keywords stick for every later question. `Store.search`
   builds a fresh config per call (`dataclasses.replace`).

## Limitations

- One known retrieval miss at k=5 (q13, a resident passenger and hotel accommodation, Art. 27):
  the agent refuses instead of answering.
- One refusal with the right excerpt in hand (q27, optional services charged without asking):
  Art. 4 § 2 was kept by the grader, but the model judged it did not cover the question.
- The fine amounts live in the Annex, which did not reach the top 5 for q33; the answer says the
  value is not in the excerpts instead of guessing, so it scores 0 key facts.
- Generation was run once per question. The model is not deterministic: in prompt v1, q14 and
  q35 flipped between answering and refusing on reruns. With 35 questions, one question moves a
  rate by 2.9 points.
- Art. 27 item I was revoked in 2026 and the compiled text keeps only "(Revogado…)", so the
  former rule is not answerable from this corpus.
- Questions are single-turn; there is no conversation memory.
- Not legal advice. The regulation changes; see [SOURCE.md](src/aprag/data/SOURCE.md) to refresh it.

## Layout

```
src/aprag/      corpus parsing, embeddings, pgvector store, LLM backends, LangGraph agent, CLI
src/aprag/data/ compiled regulation text and its provenance, shipped in the package
evals/          golden set, retrieval and generation evals, results
tests/          unit tests (no network) and pgvector integration tests (marker: db)
scripts/        corpus download
```

## License

Code: MIT. The regulation text is public domain in Brazil (see [SOURCE.md](src/aprag/data/SOURCE.md)).
EmbeddingGemma is distributed under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms),
which apply when you download it.

---

## Resumo em português

Agente RAG corretivo sobre a **Resolução ANAC nº 400/2016** (direitos do passageiro aéreo, texto
compilado com as mudanças de 2026). Busca os artigos no pgvector, um Claude Haiku 5.5 descarta
os trechos que não servem, responde citando o artigo e recusa quando a resolução não trata do
assunto.

- **Resultado:** respondeu 33 das 35 perguntas que a resolução cobre, sempre citando um artigo
  esperado e só artigos que recebeu, e recusou as 6 fora do escopo. Custo estimado de R$ 2,79
  por mil perguntas (preço de lista do Haiku 5.5); mediana de 7,7 s por pergunta (teto, medido
  pela CLI).
- **Prompt:** a versão 3 faz o modelo decidir numa linha à parte se algum trecho responde
  (`COBERTURA: sim/não`) antes de escrever; isso trouxe as recusas corretas de volta a 6 de 6
  sem perder as citações.

- **Recuperação:** EmbeddingGemma 300m com busca densa acha o artigo certo entre os 5 primeiros
  em 34 de 35 perguntas (hit@5 0,97). O MiniLM multilíngue fica em 0,77.
- **Achado:** a busca híbrida do `langchain-postgres` 0.0.19 exige todas as palavras da pergunta
  no mesmo trecho e voltou vazia em 35 de 35 perguntas; com OR ela ajuda o modelo fraco e
  atrapalha o forte. A mesma busca grava a pergunta no objeto de configuração compartilhado.
- **Como rodar:** veja [Quickstart](#quickstart). Não é aconselhamento jurídico.
