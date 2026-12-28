"""Turn text into vectors, so that similar text ends up with similar vectors.

An embedding model does that. Two implementations exist behind one interface:
the OpenAI API, and a wrapper that keeps vectors on disk so that a text is
embedded only once, however often the index is rebuilt.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from openai import OpenAI

from egyptian_law_rag.config import EMBEDDINGS_DIR, Settings

# The API takes at most 2,048 texts and 300,000 tokens per request, and at most 8,192
# tokens in one text. Small batches are easier to retry.
BATCH_SIZE = 100

# Vector stores and file names accept only these characters in a name.
_UNSAFE_CHARACTERS = re.compile(r"[^a-zA-Z0-9._-]")


class MissingApiKeyError(RuntimeError):
    """No OpenAI key was found in the environment or in the ``.env`` file."""


class Embedder(Protocol):
    """Anything that can turn texts into vectors."""

    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    """Embeddings from the OpenAI API."""

    def __init__(
        self, settings: Settings, client: OpenAI | None = None, batch_size: int = BATCH_SIZE
    ) -> None:
        if not settings.openai_api_key:
            raise MissingApiKeyError(
                "No OpenAI key found. Copy .env.example to .env in the project folder "
                "and put your key in it (see README)."
            )
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        self.batch_size = batch_size
        self._client = client or OpenAI(api_key=settings.openai_api_key)
        self.calls = 0
        self.tokens_used = 0

    @property
    def name(self) -> str:
        """Identifies the model in file names and in the vector store."""
        suffix = f"-{self.dimensions}d" if self.dimensions else ""
        return _UNSAFE_CHARACTERS.sub("-", f"openai-{self.model}{suffix}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        request: dict = {"input": batch, "model": self.model}
        if self.dimensions:
            request["dimensions"] = self.dimensions
        response = self._client.embeddings.create(**request)
        self.calls += 1
        self.tokens_used += response.usage.prompt_tokens
        # The API may return the vectors in another order than the texts went in.
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class CachedEmbedder:
    """Keeps vectors in a file, so that each text is embedded only once."""

    def __init__(self, inner: Embedder, path: Path) -> None:
        self.inner = inner
        self.path = path
        self._vectors: dict[str, np.ndarray] = self._load()

    @property
    def name(self) -> str:
        return self.inner.name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        missing = [text for text in dict.fromkeys(texts) if self._key(text) not in self._vectors]
        if missing:
            vectors = self.inner.embed_documents(missing)
            for text, vector in zip(missing, vectors, strict=True):
                self._vectors[self._key(text)] = np.asarray(vector, dtype=np.float32)
            self._save()
        return [self._vectors[self._key(text)].tolist() for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @staticmethod
    def _key(text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
        return f"v{digest}"

    def _load(self) -> dict[str, np.ndarray]:
        if not self.path.exists():
            return {}
        with np.load(self.path) as data:
            return {key: data[key] for key in data.files}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, **self._vectors)


def openai_embedder(settings: Settings) -> CachedEmbedder:
    """The embedder the commands use: OpenAI, with its vectors cached on disk."""
    inner = OpenAIEmbedder(settings)
    return CachedEmbedder(inner, EMBEDDINGS_DIR / f"{inner.name}.npz")
