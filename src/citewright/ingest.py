"""Incremental ingestion: skip unchanged files, replace changed ones, prune removed ones.

Run with `python -m citewright.ingest` (or pass a folder of papers).

Each file gets a digest: a SHA-256 fingerprint of its bytes and of the settings that shape the
index. If a file's digest matches what is already stored, the file is skipped, so a second run
over the same 15 papers takes seconds instead of re-embedding everything.
"""

import argparse
import csv
import hashlib
from pathlib import Path

from qdrant_client import models as qm

from . import models, store
from .config import get_settings
from .parsing import parse

# The file types that can be indexed.
SUFFIXES = {".pdf", ".md", ".txt"}


def load_titles(path: Path) -> dict[str, str]:
    """Titles by arXiv id, with the short name in front when the title leaves it out.

    People ask about "SRGAN", but that paper's title and many of its passages never say it.
    """
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {
            # Keep the title as it is if it already contains the short name...
            row["arxiv_id"]: row["title"]
            if row["name"].lower() in row["title"].lower()
            # ...otherwise put the name in front: "SRGAN: Photo-Realistic Single Image ...".
            else f"{row['name']}: {row['title']}"
            for row in csv.DictReader(f)
        }


def _digest(path: Path, title: str) -> str:
    """Covers the settings and the title too, because both shape what is stored.

    Changing the chunk size or the embedder re-indexes everything; correcting a title in
    papers.csv re-indexes that paper.
    """
    s = get_settings()
    h = hashlib.sha256(path.read_bytes())
    h.update(f"{s.dense_model}|{s.sparse_model}|{s.parent_chars}|{s.child_chars}|{title}".encode())
    return h.hexdigest()


def _indexed(client, name: str) -> dict[str, set[str]]:
    """Map each indexed document to the digests it is stored under."""
    if not client.collection_exists(name):
        return {}
    seen: dict[str, set[str]] = {}
    offset = None
    # Read the stored points 1,000 at a time; `offset` marks where the next page starts.
    while True:
        points, offset = client.scroll(
            name, limit=1000, offset=offset, with_payload=["doc_id", "digest"]
        )
        for p in points:
            seen.setdefault(p.payload["doc_id"], set()).add(p.payload["digest"])
        if offset is None:  # no more pages
            return seen


def ingest(corpus_dir: Path | None = None) -> dict[str, int]:
    """Bring the index in line with the folder, and return counts of what changed.

    Raises FileNotFoundError when the folder is missing or holds no papers. Papers that left the
    folder are removed from the index, so a mistyped path would otherwise empty it.
    """
    s = get_settings()
    corpus_dir = corpus_dir or s.corpus_dir
    # Every supported file in the folder, keyed by its name without extension (the arXiv id).
    files: dict[str, Path] = {}
    for path in sorted(corpus_dir.rglob("*")):
        if path.suffix.lower() in SUFFIXES:
            if path.stem in files:
                print(f"warning: {files[path.stem]} is ignored, {path} has the same name")
            files[path.stem] = path
    if not files:
        raise FileNotFoundError(f"No papers found in {corpus_dir}. The index was not changed.")

    client, name = store.get_client(), s.collection
    titles = load_titles(s.papers_csv)
    indexed = _indexed(client, name)  # what the index holds now
    stats = {"added": 0, "skipped": 0, "removed": 0, "chunks": 0}

    for doc_id, path in files.items():
        # --- 1. Skip the file if it is already indexed in exactly this version ---
        title = titles.get(doc_id, path.stem)
        digest = _digest(path, title)
        if indexed.get(doc_id) == {digest}:
            stats["skipped"] += 1
            continue

        # --- 2. Split the file into chunks ---
        chunks = parse(path, s.parent_chars, s.child_chars)
        if not chunks:
            print(f"warning: no text found in {path.name}")
            continue

        # --- 3. Compute both vectors for every chunk ---
        # Title and section go into the indexed text, so a chunk that says only "our method"
        # can still be found by the name of the paper.
        texts = [f"{title}\n{c.section}\n{c.text}" for c in chunks]
        dense = models.embed_documents(texts)
        sparse = models.sparse_documents(texts)

        # --- 4. Store the chunks ---
        store.ensure_collection(client, name, len(dense[0]))
        client.upload_points(
            name,
            [
                qm.PointStruct(
                    id=store.point_id(doc_id, digest, i),
                    vector={"dense": d.tolist(), "bm25": sp},
                    # Everything needed later to show and cite the passage.
                    payload={
                        "doc_id": doc_id,
                        "digest": digest,
                        "title": title,
                        "section": c.section,
                        "page": c.page,
                        "parent_id": f"{doc_id}#{c.parent_index}",
                        "text": c.text,
                        "parent": c.parent,
                    },
                )
                for i, (c, d, sp) in enumerate(zip(chunks, dense, sparse, strict=True))
            ],
            wait=True,  # return only once the points are saved
        )

        # --- 5. Delete this document's chunks from any older version ---
        # Remove the old version only once the new one is in place.
        old = store.doc_filter(doc_id)
        old.must_not = [qm.FieldCondition(key="digest", match=qm.MatchValue(value=digest))]
        client.delete(name, points_selector=qm.FilterSelector(filter=old))
        stats["added"] += 1
        stats["chunks"] += len(chunks)
        print(f"indexed {doc_id}: {len(chunks)} chunks")

    # --- Finally, remove documents whose files were deleted from the folder ---
    for doc_id in indexed.keys() - files.keys():
        client.delete(name, points_selector=qm.FilterSelector(filter=store.doc_filter(doc_id)))
        stats["removed"] += 1
    return stats


def main() -> None:
    """Command line entry point: `python -m citewright.ingest [folder]`."""
    parser = argparse.ArgumentParser(description="Index a folder of papers")
    parser.add_argument("corpus", nargs="?", type=Path, default=None)
    try:
        print(ingest(parser.parse_args().corpus))
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
