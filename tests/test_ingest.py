"""Ingestion and hybrid search against a real in-process Qdrant, with stand-in models."""

import numpy as np
import pytest
from qdrant_client import models as qm

from citewright import ingest, models, retrieve, store

# Stand-in models: simple word hashing instead of real embeddings. They are fast and need no
# download, but still put texts that share words close together, which is all the tests need.


def _vector(text: str) -> np.ndarray:
    v = np.zeros(64, dtype=np.float32)
    for word in text.lower().split():
        v[sum(map(ord, word)) % 64] += 1
    return v / np.linalg.norm(v)


def _sparse(text: str) -> qm.SparseVector:
    ids = sorted({sum(ord(c) * (i + 1) for i, c in enumerate(w)) for w in text.lower().split()})
    return qm.SparseVector(indices=ids, values=[1.0] * len(ids))


@pytest.fixture(autouse=True)
def stand_in_models(monkeypatch):
    monkeypatch.setattr(
        models, "embed_documents", lambda texts: np.array([_vector(t) for t in texts])
    )
    monkeypatch.setattr(
        models, "embed_queries", lambda texts: np.array([_vector(t) for t in texts])
    )
    monkeypatch.setattr(models, "sparse_documents", lambda texts: [_sparse(t) for t in texts])
    monkeypatch.setattr(models, "sparse_query", _sparse)
    monkeypatch.setattr(
        models,
        "rerank",
        lambda q, texts: [len(set(q.split()) & set(t.split())) for t in texts],
    )


@pytest.fixture
def corpus(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "a.md").write_text(
        "# Method\nThe generator uses the RRDB block without any batch normalization."
    )
    (folder / "b.md").write_text(
        "# Method\nThe network aligns frames with optical flow before fusing them."
    )
    return folder


def count(settings) -> int:
    return store.get_client().count(settings.collection).count


def test_ingest_is_incremental(corpus, settings):
    # First run: both files are new.
    assert ingest.ingest(corpus)["added"] == 2
    assert count(settings) == 2

    # Second run with nothing changed: both skipped, no duplicates.
    assert ingest.ingest(corpus) == {"added": 0, "skipped": 2, "removed": 0, "chunks": 0}
    assert count(settings) == 2

    # Change one file and delete the other: one replaced, one removed.
    (corpus / "a.md").write_text(
        "# Method\nThe generator was changed to use dense connections everywhere."
    )
    (corpus / "b.md").unlink()
    stats = ingest.ingest(corpus)
    assert (stats["added"], stats["removed"]) == (1, 1)
    assert count(settings) == 1


def test_retrieve_finds_an_exact_term(corpus):
    ingest.ingest(corpus)
    assert retrieve.retrieve("RRDB block")[0].source == "a"


def test_reranking_can_be_turned_off(corpus, settings, monkeypatch):
    ingest.ingest(corpus)
    monkeypatch.setattr(settings, "rerank_model", "")
    monkeypatch.setattr(models, "rerank", lambda *_: pytest.fail("the reranker was called"))
    assert retrieve.retrieve("RRDB block")[0].source == "a"


def test_short_name_is_added_only_when_the_title_lacks_it(settings):
    titles = ingest.load_titles(settings.papers_csv)
    assert titles["1501.00092"] == "SRCNN: Deep CNN SR"
    assert titles["2201.12288"] == "VRT: Video Restoration Transformer"
