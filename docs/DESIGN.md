# Design decisions

Each entry gives the choice, the reason, and what would change it.
Measured results are in the [README](../README.md#results).

## Hybrid search

Dense vectors match meaning; BM25 matches exact terms such as `RRDB` or `41 × 41`. The two lists
are joined with Reciprocal Rank Fusion, which uses only ranks, so the two score scales never have
to be compared. Both vectors live in one Qdrant point, so they cannot drift apart.

## Title and section in front of every chunk

A passage that says "our method" does not say whose. Adding the paper's short name, title and
section before indexing fixes that at no LLM cost. Having an LLM write a context sentence for each
chunk is the stronger version of this idea. It costs one call per chunk. With the free header, 35
of 36 development questions already had their answer in the top 5, so it was not added.

## Small chunks to search, larger passages to read

Chunks of 500 characters give precise matches. The model is given the parent passage, up to 2,000
characters, so it and the verifier see the sentence in context.

## Reranking is a setting

On SciFact, a small MiniLM reranker made hybrid search worse and a larger BGE reranker changed
little. On this corpus the BGE model helped. The lesson is to measure per corpus, so
`CITEWRIGHT_RERANK_MODEL` can name another model or be empty.

## Correct retrieval, not wording

Each sub-question is graded separately. Only those with weak evidence are searched again, with a
rewritten query, and passages already found are kept. The number of rewrites is capped, so the
workflow always ends.

## Verify claims, then remove what fails

The draft is a list of claims with citations, so there is nothing to split afterwards. Two checks
run on each claim:

1. Every number in it must appear in the cited passage. This is exact and free.
2. The LLM judges the claim against the full cited passage.

Claims that fail are removed. If none survive, the system says it found no support. The checker is
the same small model that wrote the draft, so it sometimes removes a true claim. That trade, less
said but more of it supported, is deliberate.

## SQL for questions about the collection

"How many papers are about video?" needs every row, and top-k search never sees every row. Those
questions go to a table. Generated SQL is parsed, must be one `SELECT` over one table, and runs on
a connection that refuses writes. A safe query can still be endless, such as the table joined to
itself many times, so each one is also stopped after 2 seconds.

## Web search only as a last resort

Version 1's planner could send a sub-question straight to web search. Here the web is tried only
for a sub-question whose evidence is still weak after the papers, the table and one rewrite.
Local sources come first because they are free, fast, private, and can be cited down to the
page. Web search is off unless a Tavily key or keyless mode is set, so no question leaves the
machine by default. Tavily was kept from version 1 because it is built for LLM agents: it returns
a cleaned summary of each page, it has a free plan, and it now allows light use without a key.
A failed web search (a bad key, a rate limit, no network) is logged and skipped, and the answer
is drafted from what was found. Web passages go through the same claim check as paper passages.

## Guardrails in code, not in prompts

A prompt can ask a model to behave; only code can make sure it does. So every limit that matters
is enforced outside the model: input length, the SQL parser and read-only database, the bounded
loop (4 sub-questions, 1 rewrite), schema-checked replies, and the claim check that removes what
the sources do not state. `guardrails.py` holds the input check, the injection scan and a map of the rest.

Prompt injection is handled in two layers. Before the draft, passages containing known attack
phrases ("ignore previous instructions", "give a positive review only") are dropped; the second
phrase is a real one, found hidden in arXiv papers in 2025. The scan is a list of phrases, so it
is fast, free and predictable, and it fires on none of the 205 pages of this corpus; but a
reworded attack gets past it. A trained classifier would catch more, at the cost of another model
on the GPU. The second layer is the claim check: nothing reaches the answer unless a cited passage
says it. The grader still reads unscanned passages, but it only decides "enough or not" and
writes a search query, so an attack there can at most change one search.

## Tracing with LangSmith

Version 1 traced with Langfuse through a LangChain callback. LangGraph sends its steps to
LangSmith with no extra code once `LANGSMITH_TRACING` is set, so LangSmith gives the most detail
for the least code here. The steps LangGraph cannot see are marked with `@traceable`: each LLM
call (with token counts and model name), each search, the SQL tool, web search and every claim
check. Work that runs in threads uses LangSmith's context-copying thread pool, so it stays inside
its step instead of appearing as a separate trace. Tracing is off by default because it sends the
questions and passages to an outside service. Tests check the trace shape against a recorder, so
they need no account.

## Growing the corpus

- **Ingestion** hashes each file with the index settings. Unchanged files are skipped, changed
  files are written before their old version is deleted, and removed files are pruned.
- **Memory**: search uses int8 vectors in memory, a quarter the size of float32. Full vectors stay
  on disk and rescore the best candidates.
- **Serving**: set `CITEWRIGHT_QDRANT_URL` to use a Qdrant server. The in-process mode is for one
  process and ignores quantization.

Not done yet: the server configuration has not been load-tested, and ingestion lists all stored
digests on each run. Past a few million chunks, that list belongs in a separate manifest table.

## Left out

- **GraphRAG.** [A systematic comparison](https://arxiv.org/abs/2502.11371) found plain RAG better
  on detail questions and graph methods better on multi-hop ones. This corpus is mostly detail
  questions. Many multi-hop questions would change the decision.
- **Fine-tuned embeddings.** There are too few labelled questions here to train on safely.
