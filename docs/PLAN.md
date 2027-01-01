# CiteWright: build plan

CiteWright is the second version of `agentic-research-assistant`. This file records what was
wrong with version 1, what replaces it, and how each change is measured.

## 1. Goals

Every design choice should be backed by a measurement. Version 2 must:

1. replace dense-only retrieval with a current retrieval pipeline, and show the gain;
2. correct itself by fixing *retrieval* when evidence is weak, not by rewording the answer;
3. check each claim against the passage it cites, and abstain when nothing supports it;
4. keep working as the corpus grows: incremental ingestion, quantized vectors, measured latency;
5. run end to end on local open models with no paid key, and on any OpenAI-compatible API;
6. stay small enough for one person to explain every file.

## 2. What was wrong with version 1

| # | Problem | Where | Effect |
|---|---|---|---|
| 1 | 5 of 15 arXiv IDs point to other papers (SwinIR, BasicVSR, FRVSR, VRT, SAN) | `data/corpus_manifest.json` | Eval questions ask about papers that were never indexed |
| 2 | The critic sees only the first 200 characters of each passage | `critic.py` | Its faithfulness score is not based on the evidence |
| 3 | A retry runs the same plan with the same queries | `worker.py` | Looping adds duplicates, never new evidence |
| 4 | Dense-only retrieval over 500-character chunks | `retriever.py`, `chunker.py` | Misses exact terms such as `RRDB`; chunks lack context |
| 5 | The SQL guard is a substring check | `sql_tool.py` | `SELECT * FROM users WHERE 'facts'='facts'` passes |
| 6 | Re-running ingestion inserts every chunk again | `ingest.py` | Duplicates crowd the top results |
| 7 | Every question takes the same multi-agent path | `graph.py` | Simple lookups pay the full cost |
| 8 | Eval uses keywords as ground truth and has no recorded scores | `run_eval.py` | No evidence that the system works |

Problems 1, 5 and 6 (for the facts table) were also fixed in version 1 itself in January 2027. The
measurements here were made before that.

## 3. Structure map

```text
citewright/
├── src/citewright/
│   ├── config.py       settings, all overridable from the environment
│   ├── guardrails.py   input checks, and a map of every other guardrail
│   ├── llm.py          one client for Ollama or any OpenAI-compatible API
│   ├── parsing.py      PDF -> sections -> parent and child chunks
│   ├── models.py       dense embedder, BM25 encoder, reranker
│   ├── store.py        Qdrant collection: hybrid search, quantization, upserts
│   ├── ingest.py       incremental ingestion by content hash
│   ├── retrieve.py     hybrid -> fuse -> rerank -> expand to parent
│   ├── sql_tool.py     facts table behind a parsed-SQL guard
│   ├── verify.py       claim-by-claim citation checking
│   ├── web.py          optional web search, last resort after papers and table
│   ├── graph.py        the LangGraph workflow
│   ├── api.py          FastAPI service
│   ├── mcp_server.py   the same retrieval as MCP tools
│   └── ui.py           Streamlit front end
├── evals/              retrieval ablation and answer eval
├── tests/              offline tests, no model or network needed
└── docs/               this plan and the design decisions
```

## 4. Flow

```mermaid
flowchart TD
    Q[Question] --> P[Plan: 1 to 4 sub-questions]
    P --> R[Retrieve each: hybrid + rerank]
    R --> G{Evidence sufficient?}
    G -->|no, retries left| W[Rewrite only the failed sub-questions]
    W --> R
    G -->|yes or out of retries| A[Draft with numbered citations]
    A --> V[Verify each claim against its cited passage]
    V --> O[Answer with unsupported claims removed, or abstain]
```

## 5. Old technique, new technique, and the test that decides

| Version 1 | CiteWright | Measured by |
|---|---|---|
| Dense search only | Dense + BM25, fused with RRF | Recall and nDCG on labelled data |
| Hosted Cohere reranker | Local cross-encoder | nDCG gain against added latency |
| Fixed 500-character chunks | Section-aware child chunks, parent returned | Answer-span recall on the paper corpus |
| Bare chunk text | Title and section added before indexing | Same, as an ablation |
| Retry the same plan | Grade evidence, rewrite failed sub-questions | Answer eval |
| One LLM score for the whole answer | Verdict per claim on the full passage | Answer eval |
| Chroma, unquantized | Qdrant with int8 quantization | Load test on a Qdrant server (not run yet) |

A technique that does not earn its cost in these tests is left off by default, and the result is
reported either way.

**Left out on purpose:** GraphRAG. Published comparisons find it helps on multi-hop questions and
not on detail lookups, at higher indexing cost and latency. This corpus is mostly lookups.

## 6. Order of work

1. Correct the corpus; parsing and chunking.
2. Store, ingestion and hybrid retrieval.
3. Labelled retrieval set and ablation. Pick defaults from the results.
4. Workflow, verification and SQL guard.
5. API, MCP server, UI, Docker and CI.
6. Answer eval against the version 1 design, then the README from recorded results.
