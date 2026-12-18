"""The three retrieval models. Each loads on first use and is shared by the whole process.

- Dense embedder (Qwen3-Embedding): turns text into a vector that captures its meaning, so
  "upscaling" can match "super-resolution" even though the words differ.
- Sparse encoder (BM25): weights the exact words of the text, so a rare term such as "RRDB" or
  "PixelShuffle" is matched exactly. Dense models are weak at this.
- Reranker (BGE cross-encoder): reads the question and one passage together and scores how well
  the passage answers it. Slower than the other two, so it only reorders the top candidates.

The heavy libraries are imported inside the functions, so importing this module stays fast and
the tests can run without them loading.
"""

import threading

from qdrant_client import models as qm

from .config import get_settings, shared

# The models are called from several threads; the GPU should serve one batch at a time.
_lock = threading.Lock()


def _device() -> str:
    """The device to run on: the one in the settings, otherwise the GPU if there is one."""
    import torch

    return get_settings().device or ("cuda" if torch.cuda.is_available() else "cpu")


def _dtype():
    """Half precision on the GPU: half the memory and faster. Full precision on the CPU."""
    import torch

    return torch.float16 if _device() == "cuda" else torch.float32


@shared
def _dense():
    """Load the dense embedding model once."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        get_settings().dense_model, device=_device(), model_kwargs={"torch_dtype": _dtype()}
    )
    # Chunks are at most 500 characters, so 512 tokens is plenty and keeps memory use low.
    model.max_seq_length = 512
    return model


@shared
def _sparse():
    """Load the BM25 encoder once. It runs on the CPU and needs no GPU."""
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(get_settings().sparse_model)


@shared
def _reranker(name: str):
    """Load a reranker once per model name (the evaluation compares two of them)."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        name, device=_device(), max_length=512, model_kwargs={"torch_dtype": _dtype()}
    )


def embed_documents(texts: list[str], batch_size: int = 64):
    """Dense vectors for chunks being indexed, one row per text."""
    with _lock:
        # Normalized vectors have length 1, so cosine similarity is a plain dot product.
        return _dense().encode(texts, batch_size=batch_size, normalize_embeddings=True)


def embed_queries(texts: list[str], batch_size: int = 64):
    """Dense vectors for search queries."""
    model = _dense()
    # Qwen3-Embedding is trained with an instruction on the query side only.
    prompt = "query" if "query" in (model.prompts or {}) else None
    with _lock:
        return model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, prompt_name=prompt
        )


def sparse_documents(texts: list[str]) -> list[qm.SparseVector]:
    """BM25 vectors for chunks being indexed, in the format Qdrant stores."""
    # A sparse vector lists only the words present: their ids (indices) and weights (values).
    return [
        qm.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())
        for v in _sparse().embed(texts)
    ]


def sparse_query(text: str) -> qm.SparseVector:
    """The BM25 vector for one search query."""
    v = next(iter(_sparse().query_embed(text)))  # query_embed yields one vector per query
    return qm.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())


def rerank(query: str, texts: list[str], model: str | None = None) -> list[float]:
    """Score each text against the query; a higher score means a better answer to it.

    The scores come back in the same order as `texts`. Sorting is left to the caller.
    """
    if not texts:
        return []
    encoder = _reranker(model or get_settings().rerank_model)
    with _lock:
        # The model reads each (question, passage) pair together, which is why it is accurate.
        return [float(s) for s in encoder.predict([(query, t) for t in texts], batch_size=32)]
