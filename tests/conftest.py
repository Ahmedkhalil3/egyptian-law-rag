"""Objects shared by the tests.

Everything here works offline: no API key, no network, no cost. The stand-ins
below pretend to be an embedding model and to be the OpenAI client.
"""

from types import SimpleNamespace

import httpx2
import pytest
from openai import APIError

from egyptian_law_rag.chunks import Chunk


@pytest.fixture
def make_chunk():
    """Build the chunk of an ordinary law article; override any field by name."""

    def _make(**overrides) -> Chunk:
        fields = dict(
            id="labour-14-2025/annexed/113",
            law_id="labour-14-2025",
            law_title_ar="قانون العمل",
            law_title_en="Labour Law",
            law_number=14,
            law_year=2025,
            section="work",
            law_status="in_force",
            part="annexed",
            article=113,
            chapter="الكتاب الثالث: علاقات العمل > الباب الأول: علاقات العمل الفردية",
            text="لا يجوز لصاحب العمل أن يقتطع من أجر العامل أكثر من عشرة بالمائة.",
            url="https://ar.wikisource.org/w/index.php?oldid=1",
            reference="revid 1",
        )
        fields.update(overrides)
        return Chunk(**fields)

    return _make


class CountingEmbedder:
    """Pretends to be an embedding model and remembers every call."""

    name = "counting"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class WordOverlapEmbedder:
    """Gives every word its own position, so texts are similar when they share words."""

    name = "word-overlap"
    size = 512

    def __init__(self) -> None:
        self._positions: dict[str, int] = {}
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in text.split():
            position = self._positions.setdefault(word, len(self._positions))
            vector[position] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeOpenAI:
    """Answers embedding requests the way the real API does: in batches, in any order."""

    def __init__(self) -> None:
        self.requests: list[tuple[list[str], str, dict]] = []
        self.embeddings = _FakeEmbeddings(self)


class _FakeEmbeddings:
    def __init__(self, client: FakeOpenAI) -> None:
        self._client = client

    def create(self, input: list[str], model: str, **extra) -> SimpleNamespace:
        self._client.requests.append((list(input), model, extra))
        # The vectors come back in reverse order on purpose: the real API does not
        # promise an order, and the code must not depend on one.
        data = [
            SimpleNamespace(index=index, embedding=[float(len(input[index])), 0.5])
            for index in reversed(range(len(input)))
        ]
        tokens = sum(len(text) for text in input)
        return SimpleNamespace(data=data, usage=SimpleNamespace(prompt_tokens=tokens))


class FakeChat:
    """Pretends to be the chat side of the OpenAI client, answering in the fixed structure.

    ``answer`` is returned for every requested structure, unless ``by_schema`` has an
    entry for it: a turn of a conversation asks for two different structures.
    """

    def __init__(
        self,
        answer: dict | None = None,
        by_schema: dict[type, dict] | None = None,
        refusal: str | None = None,
    ) -> None:
        self.answer = answer if answer is not None else _FOUND
        self.by_schema = by_schema or {}
        self.refusal = refusal
        self.requests: list[tuple[str, list[dict], type]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, model: str, messages: list[dict], response_format: type) -> SimpleNamespace:
        self.requests.append((model, messages, response_format))
        fields = self.by_schema.get(response_format, self.answer)
        parsed = None if self.refusal else response_format(**fields)
        message = SimpleNamespace(parsed=parsed, refusal=self.refusal)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50),
            model=model,
        )


class FailingChat(FakeChat):
    """A chat side that cannot answer at all: every request raises ``error``."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def _parse(self, model: str, messages: list[dict], response_format: type) -> SimpleNamespace:
        raise self.error


def a_rate_limit() -> APIError:
    """The error the API raises when too many requests arrive."""
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    return APIError("Rate limit reached for requests", request, body=None)


# What the fake chat answers when told nothing else: one of the articles was cited.
_FOUND = {"found": True, "answer": "واحد وعشرون يومًا (المادة 124).", "cited": ["A"]}


@pytest.fixture
def counting_embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def overlap_embedder() -> WordOverlapEmbedder:
    return WordOverlapEmbedder()


@pytest.fixture
def fake_openai() -> FakeOpenAI:
    return FakeOpenAI()


@pytest.fixture
def fake_chat() -> FakeChat:
    return FakeChat()
