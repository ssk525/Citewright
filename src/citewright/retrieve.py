"""Hybrid search, reranking, and expansion from child chunk to parent passage.

For one query:
1. Hybrid search: dense and BM25 search run together in Qdrant and are merged with RRF.
   Result: the 30 most promising child chunks.
2. Rerank: the cross-encoder reads the query with each of the 30 and puts them in a better order.
3. Expand: each child is replaced by its parent passage, and duplicates are removed, so the LLM
   reads the top 5 full passages instead of 5 fragments.
"""

from dataclasses import asdict, dataclass

from langsmith import traceable

from . import models, store
from .config import get_settings


class NotIndexed(RuntimeError):
    """Raised when a search runs before any paper has been indexed."""


@dataclass
class Passage:
    """A piece of evidence, numbered and cited in the answer."""

    source: str  # arXiv id, "papers table", or a URL
    title: str
    section: str  # the section heading; for a table result, the SQL that produced it
    page: int  # 0 when there is no page, as for table and web results
    text: str
    score: float  # higher is better; only compared with scores from the same search

    def as_dict(self) -> dict:
        """The passage as a plain dictionary, ready to send as JSON."""
        return asdict(self)


# Traced as a "retriever" step: the query, the passages returned and the time taken.
@traceable(run_type="retriever", name="retrieve")
def retrieve(query: str, top_k: int | None = None) -> list[Passage]:
    """Return the best `top_k` passages for the query, best first."""
    s = get_settings()
    client = store.get_client()
    if not client.collection_exists(s.collection):
        raise NotIndexed("Nothing is indexed yet. Run `python -m citewright.ingest` first.")

    # --- 1. Hybrid search ---
    points = store.search(
        client,
        s.collection,
        models.embed_queries([query])[0].tolist(),
        models.sparse_query(query),
        s.prefetch,
        s.rerank_candidates,
    )
    ranked = [(p.score, p.payload) for p in points]

    # --- 2. Rerank (can be turned off in the settings) ---
    if s.rerank_model:
        # The reranker sees the same title and section header that was indexed with the chunk.
        texts = [f"{p['title']}\n{p['section']}\n{p['text']}" for _, p in ranked]
        scores = models.rerank(query, texts)
        # Replace the search scores with the reranker's scores, then sort, best first.
        ranked = [(score, p) for score, (_, p) in zip(scores, ranked, strict=True)]
        ranked.sort(key=lambda pair: pair[0], reverse=True)

    # --- 3. Expand each child to its parent, keeping the first `top_k` distinct parents ---
    passages: dict[str, Passage] = {}
    for score, p in ranked:
        # Several children can share a parent; the best-scoring one sets its rank.
        if p["parent_id"] not in passages:
            passages[p["parent_id"]] = Passage(
                p["doc_id"], p["title"], p["section"], p["page"], p["parent"], score
            )
        if len(passages) == (top_k or s.top_k):
            break
    # Dictionaries keep insertion order, so the passages stay sorted best first.
    return list(passages.values())
