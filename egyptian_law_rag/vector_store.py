"""Store chunks together with their vectors, and find the ones nearest to a question.

The store is Chroma in its simplest form: a folder on disk, no server. Vectors
from different embedding models cannot be compared, so each model gets its own
collection.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np

from egyptian_law_rag.chunks import Chunk

# Cosine distance, so that "distance" does not depend on how long a vector is.
_SPACE = {"hnsw:space": "cosine"}
_ADD_BATCH = 500


class VectorStore:
    def __init__(self, path: Path, collection: str) -> None:
        # embedding_function=None: vectors are always supplied by the caller, and the
        # default function would download a model that is not needed here.
        # Telemetry is off: nothing about this project should leave the machine unasked.
        self._client = chromadb.PersistentClient(
            path=str(path), settings=chromadb.Settings(anonymized_telemetry=False)
        )
        self._name = collection
        self._collection = self._client.get_or_create_collection(
            collection, embedding_function=None, metadata=_SPACE
        )

    @property
    def count(self) -> int:
        """How many chunks the store holds."""
        return self._collection.count()

    @property
    def fingerprint(self) -> str | None:
        """Identifies the dataset the store was built from, or None after a reset."""
        return (self._collection.metadata or {}).get("dataset")

    def reset(self, dataset_fingerprint: str) -> None:
        """Empty the collection and note which dataset it will be filled from."""
        self._client.delete_collection(self._name)
        self._collection = self._client.get_or_create_collection(
            self._name, embedding_function=None, metadata={**_SPACE, "dataset": dataset_fingerprint}
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for start in range(0, len(chunks), _ADD_BATCH):
            batch = chunks[start : start + _ADD_BATCH]
            self._collection.add(
                ids=[chunk.id for chunk in batch],
                embeddings=embeddings[start : start + _ADD_BATCH],
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk.to_metadata() for chunk in batch],
            )

    def query(
        self, embedding: list[float], k: int, where: dict | None = None
    ) -> list[tuple[Chunk, float]]:
        """Return the ``k`` nearest chunks with their cosine similarity (1 is identical)."""
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where,
            include=["metadatas", "documents", "distances"],
        )
        hits = []
        for metadata, document, distance in zip(
            result["metadatas"][0], result["documents"][0], result["distances"][0], strict=True
        ):
            hits.append((Chunk.from_metadata(metadata, document), 1.0 - distance))
        return hits

    def chunks(self) -> list[Chunk]:
        """Every chunk in the store, in no particular order."""
        result = self._collection.get(include=["metadatas", "documents"])
        return [
            Chunk.from_metadata(metadata, document)
            for metadata, document in zip(result["metadatas"], result["documents"], strict=True)
        ]

    def lookup(self, embedding: list[float], ids: list[str]) -> list[tuple[Chunk, float]]:
        """The chunks with these ids, each with its cosine similarity to ``embedding``.
        An id the store does not hold is left out."""
        if not ids:
            return []
        result = self._collection.get(ids=ids, include=["metadatas", "documents", "embeddings"])
        length = np.linalg.norm(embedding)
        found = []
        for metadata, document, vector in zip(
            result["metadatas"], result["documents"], result["embeddings"], strict=True
        ):
            other = np.linalg.norm(vector)
            similarity = (
                float(np.dot(embedding, vector) / (length * other)) if length and other else 0.0
            )
            found.append((Chunk.from_metadata(metadata, document), similarity))
        return found
