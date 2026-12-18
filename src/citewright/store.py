"""The Qdrant collection: one dense and one BM25 vector per child chunk.

Qdrant is the vector database. Each stored item (a "point") holds:
- two vectors: "dense" for search by meaning, "bm25" for search by exact words;
- a payload: the chunk text, its parent passage, title, section, page and file digest.

Qdrant runs in one of two modes, chosen in the settings:
- in-process: no server, data saved to a local folder; simple, but one process at a time;
- server: set CITEWRIGHT_QDRANT_URL (Docker Compose starts one); for larger data and many users.
"""

import atexit
import uuid

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .config import get_settings, shared


@shared
def get_client() -> QdrantClient:
    """The one Qdrant connection the whole process shares."""
    s = get_settings()
    client = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=s.qdrant_path)
    # Close it cleanly when the program exits, so the local files are not left locked.
    atexit.register(client.close)
    return client


def ensure_collection(client: QdrantClient, name: str, dense_size: int) -> None:
    """Create the collection on first use. Does nothing if it already exists.

    Args:
        dense_size: length of the dense vectors, which depends on the embedding model.
    """
    if client.collection_exists(name):
        return
    client.create_collection(
        name,
        # Full vectors stay on disk; the int8 copies used for search stay in memory.
        vectors_config={
            "dense": qm.VectorParams(size=dense_size, distance=qm.Distance.COSINE, on_disk=True)
        },
        # The IDF half of BM25 is computed by Qdrant, so it stays right as documents change.
        sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        # int8 quantization stores each number in 1 byte instead of 4: a quarter of the memory.
        quantization_config=qm.ScalarQuantization(
            scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, always_ram=True)
        ),
        on_disk_payload=True,  # the chunk texts are read from disk, only for the final results
    )
    if get_settings().qdrant_url:  # the in-process mode has no payload indexes
        # An index on doc_id makes "delete every chunk of this paper" fast on a server.
        client.create_payload_index(name, "doc_id", qm.PayloadSchemaType.KEYWORD)


def point_id(doc_id: str, digest: str, index: int) -> str:
    """The same content always gets the same id, so a repeated ingest cannot duplicate it."""
    # uuid5 is a hash, not a random number: the same input always gives the same id.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{digest}:{index}"))


def doc_filter(doc_id: str) -> qm.Filter:
    """A filter that selects every chunk of one document."""
    return qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])


def search(
    client: QdrantClient,
    name: str,
    dense: list[float] | None,
    sparse: qm.SparseVector | None,
    prefetch: int,
    limit: int,
) -> list[qm.ScoredPoint]:
    """Hybrid search when both vectors are given, otherwise the one that is.

    Args:
        dense: the query's meaning vector, or None to skip dense search.
        sparse: the query's BM25 vector, or None to skip keyword search.
        prefetch: how many candidates each search returns before the two lists are merged.
        limit: how many results to return in the end.
    """
    # Search runs on the compact int8 vectors. Rescoring then rechecks the best 2 x limit
    # candidates with the full vectors, which recovers almost all of the lost accuracy.
    rescore = qm.SearchParams(
        quantization=qm.QuantizationSearchParams(rescore=True, oversampling=2.0)
    )
    if dense is not None and sparse is not None:
        # Run both searches inside Qdrant, then merge the two ranked lists with RRF
        # (Reciprocal Rank Fusion): a chunk ranked high by either search, or by both, ends up
        # near the top. It uses only the ranks, so the two kinds of score never need comparing.
        result = client.query_points(
            name,
            prefetch=[
                qm.Prefetch(query=dense, using="dense", limit=prefetch, params=rescore),
                qm.Prefetch(query=sparse, using="bm25", limit=prefetch),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
        )
    elif dense is not None:
        # Dense only (used by the evaluation, to measure each part on its own).
        result = client.query_points(
            name, query=dense, using="dense", limit=limit, search_params=rescore
        )
    else:
        # BM25 only (also for the evaluation).
        result = client.query_points(name, query=sparse, using="bm25", limit=limit)
    return result.points
