# CiteWright

Question answering over research papers, with every citation checked before you see it.

CiteWright searches by meaning and by exact terms, grades what it finds, and searches again when
the evidence is weak. It then checks each claim against the passage it cites. Claims without
support are removed, and if none are left it says so. It runs on local open models with no API key,
or on any OpenAI-compatible API.

## How it works

```mermaid
flowchart TD
    Q[Question] --> P[Plan: 1 to 4 sub-questions]
    P -->|text| R[Hybrid search: dense + BM25, RRF, rerank]
    P -->|table| S[SQL over paper metadata, parsed and read-only]
    R --> G{Enough evidence?}
    S --> G
    G -->|no, once| W[Rewrite only the failed queries]
    W --> R
    G -->|yes| D[Draft as a list of cited claims]
    D --> V[Check each claim against its full passage]
    V --> A[Answer, or no support found]
```

The reasons behind each step, and what was left out, are in [docs/DESIGN.md](docs/DESIGN.md).

## Results

Version 1 of this project used dense search over fixed-size chunks, a fixed plan on every retry and
one score for the whole answer. Both systems below use the same LLM, embedding model, reranker and
papers, so the difference comes from the method.

**Answers.** 24 held-out questions, with `qwen3.5:4b` answering and `qwen3:14b` judging:

| | Version 1 | CiteWright |
|---|---|---|
| Answerable questions correct | 10/20 | **17/20** |
| Unanswerable questions refused | 4/4 | 4/4 |
| Sentences supported by the evidence | 57/61 | 31/31 |
| Median time on one RTX A4000 | 12.1 s | 7.3 s |

**Finding the right passage.** 16 held-out questions, adding one step at a time:

| | In top 5 | First | MRR@5 |
|---|---|---|---|
| Version 1: fixed chunks, dense search, rerank | 8/16 | 7/16 | 0.469 |
| Section-aware chunks | 8/16 | 6/16 | 0.408 |
| + BM25, fused with RRF | 11/16 | 8/16 | 0.575 |
| + name, title and section on each chunk | 16/16 | 9/16 | 0.734 |
| + return the parent passage | **16/16** | **11/16** | **0.807** |
| Same, without the reranker | 13/16 | 7/16 | 0.573 |

**Public benchmark.** SciFact, 300 questions over 5,183 abstracts, nDCG@10:

| BM25 | Dense | Hybrid | Hybrid + MiniLM reranker | Hybrid + BGE reranker |
|---|---|---|---|---|
| 0.683 | 0.701 | 0.743 | 0.699 | **0.746** |

Reranking helped on the papers and did not on SciFact, where the smaller model made results worse.
It is a setting for that reason.

These results were recorded with version 2.0.0 and have not been run again since. Version 2.1.0 does
not change search, but its number check is stricter, so it can remove a claim that 2.0.0 kept.

The 48 development questions were used to find and fix problems, and the 24 test questions were
written after the last change to the system. The scorer was made stricter after reading version 1's
test answers, and applied to both. The same author wrote both question sets. Recorded results are in
[evals/results](evals/results).

## Quickstart

You need Python 3.11 or later and [Ollama](https://ollama.com). A GPU is used if there is one.

```bash
ollama pull qwen3.5:4b
pip install -e .
python scripts/download_corpus.py     # 15 papers from arXiv, ids checked against titles
python -m citewright.ingest           # skips unchanged papers when run again
streamlit run src/citewright/ui.py
```

On Windows, `pip` installs the CPU build of PyTorch. For an NVIDIA GPU, first run
`pip install torch --index-url https://download.pytorch.org/whl/cu128`.

Other ways to use it:

| | |
|---|---|
| HTTP API | `uvicorn citewright.api:app`, then open `http://localhost:8000/docs` |
| MCP server | `python -m citewright.mcp_server` |
| Docker, with a Qdrant server | `docker compose up --build`, then `docker compose run --rm api python -m citewright.ingest` |

The in-process Qdrant allows one process at a time. To run the page and the API together, use
Docker or set `CITEWRIGHT_QDRANT_URL`. All settings are listed in
[config.py](src/citewright/config.py), with the common ones in [.env.example](.env.example).

To use your own papers, put PDF, Markdown or text files in `data/corpus` and list their titles in
`data/papers.csv`.

**Web search (optional).** A sub-question that the papers and the table still cannot answer after
one rewrite can go to the web, through [Tavily](https://tavily.com). It is off by default. Set
`CITEWRIGHT_TAVILY_API_KEY` (the free plan allows 1,000 searches a month), or set
`CITEWRIGHT_WEB_KEYLESS=true` to try it without an account, with a lower rate limit. Web results
go through the same claim check as the papers, and a failed web search does not stop the answer.
Without a key, the web page says so and explains how to add one.

**Tracing with LangSmith (optional).** Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` (in
the environment or `.env`) to record every question in [LangSmith](https://smith.langchain.com) as
one nested trace: each workflow step, each LLM call with its prompt, reply and token counts, each
search, SQL query and web search, and each claim check with its verdict, all with timings. It is
off by default; when on, questions and passages are sent to LangSmith.

## Guardrails

Rules enforced in code, so they hold whatever the model does. The full map is in
[guardrails.py](src/citewright/guardrails.py).

| Where | Guardrail |
|---|---|
| Input | Questions are tidied and must be 3 to 2,000 characters, at every entry point |
| Retrieved text | Passages that read like orders to the model ("ignore previous instructions", "give a positive review only") are dropped before the draft, and listed on the page. Titles are scanned too, and invisible characters are removed first |
| SQL tool | Parsed: one `SELECT` over the papers table only; the database itself is read-only; at most 50 rows and 2 seconds |
| Web search | Off unless a key or keyless mode is set; a failure is skipped, not fatal |
| Workflow | At most 4 sub-questions and 1 rewrite, so a run always ends; LLM replies must match a schema |
| Output | Each claim needs a valid citation, its numbers must appear in the cited passage (citation markers and section numbers do not count), and a second LLM check must agree; unsupported claims are removed, and with none left it says no support was found |

Prompt injection is handled in two layers. On the way in, a phrase scan drops passages that give
orders to the model; in 2025, such phrases were found hidden in white text in real arXiv papers.
It fires on none of the 205 pages of the papers here. A scan only knows phrases it has seen, so on
the way out the claim check still applies: a claim survives only if a cited passage states it.

## Reproduce the results

```bash
python evals/retrieval.py papers
python evals/retrieval.py scifact --data path/to/scifact
python evals/answers.py run v1
python evals/answers.py run citewright
python evals/answers.py judge
```

## Development

```bash
pip install -e .[dev]
pytest          # needs no model and no network
ruff check .
```

CI also builds the Docker image, starts the API, the page and a Qdrant server, and runs ingestion and
search against that server with stand-in models.

## Limits

- The test sets are small, so read the results as a direction, not as exact rates.
- The Qdrant server configuration is tested in CI on a few documents, but not load-tested.
- The model that checks claims is the same small one that writes them. It sometimes removes a true
  claim.
- Tables and figures in PDFs are read as plain text.
- Web search and LangSmith tracing are tested against stand-ins, not the live services.
- The prompt-injection scan matches known phrases; a reworded attack gets past it and is left to
  the claim check.

## License

MIT
