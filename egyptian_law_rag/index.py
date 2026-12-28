"""Build the search index from the article dataset.

    uv run python -m egyptian_law_rag.index            # build it if the dataset changed
    uv run python -m egyptian_law_rag.index --rebuild  # throw the old index away and start over

Vectors are cached, so rebuilding after a change to the data costs nothing
for the articles that stayed the same.
"""

from __future__ import annotations

import argparse
import hashlib
import time

from egyptian_law_rag.chunks import Chunk, load_chunks
from egyptian_law_rag.config import MissingApiKeyError, get_settings
from egyptian_law_rag.embeddings import Embedder
from egyptian_law_rag.retrieval import open_retriever
from egyptian_law_rag.vector_store import VectorStore


def dataset_fingerprint(chunks: list[Chunk]) -> str:
    """A short identifier of the dataset's content; changes when any article changes, in
    its text or in what is stored with it, such as the status of its law."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.model_dump_json().encode("utf-8"))
    return digest.hexdigest()[:16]


def fill_store(
    chunks: list[Chunk], embedder: Embedder, store: VectorStore, rebuild: bool = False
) -> str:
    """Make the store hold exactly ``chunks``. Returns ``"up to date"`` or ``"rebuilt"``."""
    fingerprint = dataset_fingerprint(chunks)
    if not rebuild and store.fingerprint == fingerprint and store.count == len(chunks):
        return "up to date"

    # Embed before clearing the store: if embedding fails, the old index is still there.
    embeddings = embedder.embed_documents([chunk.to_embed_text() for chunk in chunks])
    store.reset(fingerprint)
    store.add(chunks, embeddings)
    return "rebuilt"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the search index.")
    parser.add_argument(
        "--rebuild", action="store_true", help="start over even if the index looks current"
    )
    args = parser.parse_args(argv)

    try:
        retriever = open_retriever(get_settings())
    except MissingApiKeyError as error:
        # One readable line instead of a traceback.
        raise SystemExit(str(error)) from None
    chunks = load_chunks()
    started = time.perf_counter()
    status = fill_store(chunks, retriever.embedder, retriever.store, args.rebuild)
    if status == "up to date":
        print(f"The index is up to date: {retriever.store.count} articles.")
        return
    elapsed = time.perf_counter() - started
    tokens = getattr(retriever.embedder.inner, "tokens_used", None)
    print(f"Built the index: {retriever.store.count} articles in {elapsed:.1f} s.")
    if tokens is not None:
        print(f"Embedded {tokens:,} tokens.")


if __name__ == "__main__":
    main()
