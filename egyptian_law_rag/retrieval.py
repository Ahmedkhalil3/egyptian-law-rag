"""Find the articles that are most likely to answer a question."""

from __future__ import annotations

from dataclasses import dataclass
from string import ascii_uppercase

from egyptian_law_rag.chunks import Chunk
from egyptian_law_rag.config import VECTOR_DB_DIR, Settings, get_settings
from egyptian_law_rag.embeddings import Embedder, openai_embedder
from egyptian_law_rag.vector_store import VectorStore


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: 1 points the same way, 0 is unrelated
    rank: int  # 1 is the best result

    @property
    def label(self) -> str:
        """The letter the model knows this article by, "A" for the best result.

        A letter, never a number: the first real run showed the model answering "cited: 2"
        for "Article 2", which named the second article of the list, one of a repealed law.
        """
        return ascii_uppercase[self.rank - 1]


class Retriever:
    """Searches the index for a question."""

    def __init__(self, embedder: Embedder, store: VectorStore, k: int = 8) -> None:
        self.embedder = embedder
        self.store = store
        self.k = k

    def search(
        self, query: str, section: str | None = None, k: int | None = None
    ) -> list[SearchResult]:
        """Return the nearest articles, best first.

        ``section`` restricts the search to one section of the law, such as ``"work"``.
        """
        embedding = self.embedder.embed_query(query)
        hits = self.store.query(
            embedding, k or self.k, where={"section": section} if section else None
        )
        return [
            SearchResult(chunk, score, rank) for rank, (chunk, score) in enumerate(hits, start=1)
        ]


def open_retriever(settings: Settings | None = None) -> Retriever:
    """The retriever the commands use: OpenAI embeddings, cached, stored on disk."""
    settings = settings or get_settings()
    embedder = openai_embedder(settings)
    return Retriever(embedder, VectorStore(VECTOR_DB_DIR, embedder.name), settings.retrieval_k)
