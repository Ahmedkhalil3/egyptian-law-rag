"""Find the articles that are most likely to answer a question.

The search by meaning (embeddings) fills the list: it is the better one, and a
first place of its own is worth more than anything the words can say. Words
(BM25) are given the last place only, for what meaning misses: an article that
is short, or that carries a number the question names.
"""

from __future__ import annotations

from dataclasses import dataclass
from string import ascii_uppercase

from egyptian_law_rag.chunks import Chunk
from egyptian_law_rag.config import VECTOR_DB_DIR, Settings, get_settings
from egyptian_law_rag.embeddings import Embedder, openai_embedder
from egyptian_law_rag.keywords import KeywordIndex
from egyptian_law_rag.vector_store import VectorStore


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity to the question: 1 points the same way, 0 is unrelated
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

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        k: int = 8,
        keywords: KeywordIndex | None = None,
    ) -> None:
        """Without ``keywords``, only the search by meaning runs."""
        self.embedder = embedder
        self.store = store
        self.k = k
        self.keywords = keywords

    def search(
        self, query: str, section: str | None = None, k: int | None = None
    ) -> list[SearchResult]:
        """Return the articles nearest to the question, best first.

        ``section`` restricts the search to one section of the law, such as ``"work"``.
        """
        k = k or self.k
        embedding = self.embedder.embed_query(query)
        by_meaning = self.store.query(embedding, k, where={"section": section} if section else None)
        found = {chunk.id: (chunk, score) for chunk, score in by_meaning}
        order = [chunk.id for chunk, _ in by_meaning]
        if self.keywords is not None and k > 1:
            # The last place goes to the best article by words, when it is not in the list
            # already. Otherwise it stays with the last article by meaning.
            by_words = self.keywords.search(query, k, section)
            last = next((article for article, _ in by_words if article not in order[:-1]), None)
            if last is not None:
                order = order[:-1] + [last]
        # An article that only the words found is given its similarity too, so that
        # every result carries the same measure.
        brought_by_words = [article for article in order if article not in found]
        for chunk, score in self.store.lookup(embedding, brought_by_words):
            found[chunk.id] = (chunk, score)
        return [SearchResult(*found[article], rank) for rank, article in enumerate(order, start=1)]


def open_retriever(settings: Settings | None = None) -> Retriever:
    """The retriever the commands use: OpenAI embeddings, cached, stored on disk, and a
    search by words over what the store holds."""
    settings = settings or get_settings()
    embedder = openai_embedder(settings)
    store = VectorStore(VECTOR_DB_DIR, embedder.name)
    return Retriever(embedder, store, settings.retrieval_k, KeywordIndex(store.chunks()))
