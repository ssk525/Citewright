"""Measure each retrieval stage separately.

    python evals/retrieval.py scifact --data path/to/scifact   (public, labelled by its authors)
    python evals/retrieval.py papers                           (this corpus, evals/questions.json)

SciFact comes from https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip

This is an ablation: start from version 1's setup and add one change at a time, so each change
gets its own measured effect. Metrics:
- recall@10: the share of the relevant documents that appear in the top 10.
- nDCG@10: like recall, but a relevant document counts for more the higher it is ranked.
- answer_in_top_5 / top_1: how often a passage holding the answer is in the top 5 / ranked first.
- MRR@5: the average of 1 / (rank of the first passage holding the answer), 0 if not in the top 5.
"""

import argparse
import json
import math
import re
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from citewright import models, store
from citewright.config import get_settings
from citewright.ingest import load_titles
from citewright.parsing import _pages, parse

RESULTS = Path("evals/results")
# A small, fast reranker, compared against the default BGE reranker.
MINILM = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Index:
    """A throwaway in-process collection holding dense and BM25 vectors for `texts`."""

    def __init__(self, texts: list[str], cache: Path | None = None) -> None:
        self.texts = texts
        # Reranker scores, keyed by (model, query, text position), so none is computed twice.
        self.scores: dict[tuple[str, str, int], float] = {}
        # Embedding 5,000 documents takes minutes, so the vectors can be saved and reloaded.
        if cache and cache.exists():
            dense = np.load(cache)
        else:
            dense = models.embed_documents(texts, batch_size=32)
            if cache:
                np.save(cache, dense)
        sparse = models.sparse_documents(texts)
        # ":memory:" keeps the collection in RAM only; it disappears when the script ends.
        self.client = QdrantClient(":memory:")
        store.ensure_collection(self.client, "eval", len(dense[0]))
        self.client.upload_points(
            "eval",
            [
                # The point id is the text's position in `texts`.
                qm.PointStruct(id=i, vector={"dense": d.tolist(), "bm25": s})
                for i, (d, s) in enumerate(zip(dense, sparse, strict=True))
            ],
        )

    def search(self, query: str, mode: str, limit: int) -> list[int]:
        """Positions of the best `limit` texts. mode is "dense", "bm25" or "hybrid"."""
        dense = models.embed_queries([query])[0].tolist() if mode != "bm25" else None
        sparse = models.sparse_query(query) if mode != "dense" else None
        return [
            p.id for p in store.search(self.client, "eval", dense, sparse, max(50, limit), limit)
        ]

    def reranked(self, query: str, mode: str, depth: int, model: str) -> list[int]:
        """Scores are remembered, so a pair that two configurations share is scored once."""
        ids = self.search(query, mode, depth)
        # Score only the (query, text) pairs not seen before.
        new = [i for i in ids if (model, query, i) not in self.scores]
        for i, score in zip(
            new, models.rerank(query, [self.texts[i] for i in new], model), strict=True
        ):
            self.scores[model, query, i] = score
        return sorted(ids, key=lambda i: self.scores[model, query, i], reverse=True)


def timed(function: Callable[[str], list], queries: list[str]) -> tuple[list[list], float]:
    """Run one query at a time, as a user would, and return the results and median ms."""
    function("warm up")  # load the models before timing
    results, times = [], []
    for q in queries:
        start = time.perf_counter()
        results.append(function(q))
        times.append((time.perf_counter() - start) * 1000)
    return results, round(statistics.median(times), 1)


def save(name: str, rows: list[dict]) -> None:
    """Write the result table to evals/results/<name>.json and print it."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row)


def scifact(data: Path) -> None:
    """Compare search methods and rerankers on SciFact, a public labelled benchmark."""
    # --- Load the dataset (BEIR format) ---
    corpus = [json.loads(line) for line in (data / "corpus.jsonl").open(encoding="utf-8")]
    position = {d["_id"]: i for i, d in enumerate(corpus)}  # document id -> position in corpus
    queries = {
        q["_id"]: q["text"]
        for q in map(json.loads, (data / "queries.jsonl").open(encoding="utf-8"))
    }
    # gold[query id] = positions of the documents labelled relevant to it.
    gold: dict[str, set[int]] = {}
    for line in (data / "qrels/test.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        query, doc, score = line.split("\t")
        if int(score) > 0:
            gold.setdefault(query, set()).add(position[doc])

    # --- The configurations to compare, each returning the top 10 positions ---
    index = Index([f"{d['title']}\n{d['text']}" for d in corpus], cache=data / "dense.npy")
    bge = get_settings().rerank_model
    configs: dict[str, Callable[[str], list[int]]] = {
        "BM25 only": lambda q: index.search(q, "bm25", 10),
        "Dense only": lambda q: index.search(q, "dense", 10),
        "Hybrid (RRF)": lambda q: index.search(q, "hybrid", 10),
        "Dense + MiniLM rerank": lambda q: index.reranked(q, "dense", 30, MINILM)[:10],
        "Hybrid + MiniLM rerank": lambda q: index.reranked(q, "hybrid", 30, MINILM)[:10],
        "Dense + BGE rerank": lambda q: index.reranked(q, "dense", 30, bge)[:10],
        "Hybrid + BGE rerank": lambda q: index.reranked(q, "hybrid", 30, bge)[:10],
    }

    # --- Score each configuration ---
    rows = []
    for name, function in configs.items():
        found = [function(queries[q]) for q in gold]
        recall, ndcg = [], []
        for ids, relevant in zip(found, gold.values(), strict=True):
            # nDCG: each relevant hit is worth 1 / log2(rank + 1), so rank 1 is worth the most.
            gains = [1 / math.log2(r + 2) for r, i in enumerate(ids) if i in relevant]
            # The best possible total, if all relevant documents were ranked first.
            ideal = sum(1 / math.log2(r + 2) for r in range(min(len(relevant), 10)))
            recall.append(len(set(ids) & relevant) / len(relevant))
            ndcg.append(sum(gains) / ideal)
        rows.append(
            {
                "config": name,
                "recall@10": round(statistics.mean(recall), 4),
                "ndcg@10": round(statistics.mean(ndcg), 4),
                "queries": len(gold),
                "documents": len(corpus),
            }
        )
    save("retrieval_scifact", rows)


def _plain(text: str) -> str:
    """Lowercase letters, digits and % only, so line breaks and hyphens do not block a match."""
    return re.sub(r"[^a-z0-9%]", "", text.lower())


def papers() -> None:
    """The ablation on this project's own papers and labelled questions."""
    s = get_settings()
    # Only questions about one paper, since those have a single known source passage.
    questions = [q for q in json.loads(Path("evals/questions.json").read_text("utf-8")) if q["doc"]]
    titles = load_titles(s.papers_csv)
    files = sorted(s.corpus_dir.glob("*.pdf"))

    # Version 1: fixed 500-character windows over each page, nothing added.
    fixed = [
        (f.stem, page[i : i + 500])
        for f in files
        for page in _pages(f)
        for i in range(0, len(page), 425)
    ]
    # CiteWright's section-aware chunks, as (doc id, Chunk).
    chunks = [(f.stem, c) for f in files for c in parse(f, s.parent_chars, s.child_chars)]

    # Three indexes: version 1 chunks, new chunks as bare text, new chunks with their header.
    v1 = Index([text for _, text in fixed])
    bare = Index([c.text for _, c in chunks])
    headed = Index([f"{titles[d]}\n{c.section}\n{c.text}" for d, c in chunks])

    def child(ids: list[int]) -> list[tuple[str, str]]:
        """Return the child chunks themselves."""
        return [(chunks[i][0], chunks[i][1].text) for i in ids]

    def parent(ids: list[int]) -> list[tuple[str, str]]:
        """Return the parent passages instead, without duplicates."""
        return list(dict.fromkeys((chunks[i][0], chunks[i][1].parent) for i in ids))

    # Each row adds one change to the row above it.
    model = s.rerank_model
    configs = {
        "v1: fixed chunks, dense + rerank": lambda q: [
            fixed[i] for i in v1.reranked(q, "dense", 20, model)
        ],
        "Section-aware chunks, dense + rerank": lambda q: child(
            bare.reranked(q, "dense", 30, model)
        ),
        "+ hybrid": lambda q: child(bare.reranked(q, "hybrid", 30, model)),
        "+ title and section header": lambda q: child(headed.reranked(q, "hybrid", 30, model)),
        "+ return parent passage": lambda q: parent(headed.reranked(q, "hybrid", 30, model)),
        "Same, without reranking": lambda q: parent(headed.search(q, "hybrid", 30)),
    }
    rows = []
    for name, function in configs.items():
        for index in (v1, bare, headed):
            index.scores.clear()  # so that no configuration is timed with another's scores
        found, ms = timed(function, [q["q"] for q in questions])
        # Report the development and the held-out test questions separately.
        for split in ("dev", "test"):
            ranks, missed = [], []
            chosen = [(p, q) for p, q in zip(found, questions, strict=True) if q["split"] == split]
            for passages, q in chosen:
                # The rank (1 to 5) of the first passage from the right paper that contains one
                # of the labelled answer spans, or 0 if none of the top 5 does.
                hits = (
                    r
                    for r, (doc, text) in enumerate(passages[:5], start=1)
                    if doc == q["doc"] and any(_plain(x) in _plain(text) for x in q["spans"])
                )
                ranks.append(next(hits, 0))
                if not ranks[-1]:
                    missed.append(q["id"])
            rows.append(
                {
                    "config": name,
                    "split": split,
                    "answer_in_top_1": f"{sum(r == 1 for r in ranks)}/{len(ranks)}",
                    "answer_in_top_5": f"{sum(r > 0 for r in ranks)}/{len(ranks)}",
                    "mrr@5": round(statistics.mean(1 / r if r else 0 for r in ranks), 3),
                    # How much text the LLM would read: the cost side of returning parents.
                    "context_chars": round(
                        statistics.mean(sum(len(t) for _, t in p[:5]) for p, _ in chosen)
                    ),
                    "median_ms": ms,
                    "missed": missed,
                }
            )
    save("retrieval_papers", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=["scifact", "papers"])
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.set == "papers":
        papers()
    elif args.data:
        scifact(args.data)
    else:
        parser.error("scifact needs --data")
