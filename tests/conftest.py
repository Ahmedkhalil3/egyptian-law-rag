"""Objects shared by the tests.

Everything here works offline: no API key, no network, no cost. The stand-ins
below pretend to be an embedding model and to be the OpenAI client.
"""

from __future__ import annotations

import json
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
    entry for it: a turn of a conversation asks for two different structures. A
    streamed answer (``completions.stream``) arrives in pieces of ``piece_size``
    characters, or cut at the places in ``cuts``; with ``escaped`` every Arabic letter
    is written as an escape.
    """

    def __init__(
        self,
        answer: dict | None = None,
        by_schema: dict[type, dict] | None = None,
        refusal: str | None = None,
        piece_size: int = 6,
        cuts: list[int] | None = None,
        escaped: bool = False,
    ) -> None:
        self.answer = answer if answer is not None else _FOUND
        self.by_schema = by_schema or {}
        self.refusal = refusal
        self.piece_size = piece_size
        self.cuts = cuts
        # True writes every Arabic letter as an escape, as the API may.
        self.escaped = escaped
        self.requests: list[tuple[str, list[dict], type]] = []
        # What was passed to ``stream`` beyond the model, the messages and the structure.
        self.stream_options: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(parse=self._parse, stream=self._stream)
        )

    def _parse(self, model: str, messages: list[dict], response_format: type) -> SimpleNamespace:
        return self._completion(model, messages, response_format)

    def _stream(self, model: str, messages: list[dict], response_format: type, **extra):
        self.stream_options.append(extra)
        completion = self._completion(model, messages, response_format)
        text = completion.content or ""
        places = range(0, len(text), self.piece_size) if self.cuts is None else self.cuts
        return _FakeStream(completion, sorted({0, len(text), *places}))

    def _completion(
        self, model: str, messages: list[dict], response_format: type
    ) -> SimpleNamespace:
        self.requests.append((model, messages, response_format))
        fields = self.by_schema.get(response_format, self.answer)
        parsed = None if self.refusal else response_format(**fields)
        message = SimpleNamespace(parsed=parsed, refusal=self.refusal)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50),
            model=model,
            # The text the model wrote, as it travels in a stream.
            content=(None if self.refusal else json.dumps(fields, ensure_ascii=self.escaped)),
        )


class _FakeStream:
    """What ``completions.stream`` gives back, as the real library does: events while the
    text of the answer arrives, then the whole answer once it is complete."""

    def __init__(self, completion: SimpleNamespace, cuts: list[int]) -> None:
        self._completion = completion
        self._cuts = cuts

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *exception) -> None:
        return None

    def __iter__(self):
        message = self._completion.choices[0].message
        if message.refusal:
            # A refusal arrives as its own kind of text, not in the structure asked for.
            half = message.refusal[: len(message.refusal) // 2]
            yield SimpleNamespace(type="refusal.delta", delta=half, snapshot=half)
            yield SimpleNamespace(
                type="refusal.delta", delta=message.refusal[len(half) :], snapshot=message.refusal
            )
            yield SimpleNamespace(type="refusal.done", refusal=message.refusal)
            return
        text = self._completion.content
        for start, stop in zip(self._cuts, self._cuts[1:], strict=False):
            yield SimpleNamespace(type="chunk")
            yield SimpleNamespace(
                type="content.delta", delta=text[start:stop], snapshot=text[:stop]
            )
        yield SimpleNamespace(type="content.done", content=text, parsed=message.parsed)

    def get_final_completion(self) -> SimpleNamespace:
        return self._completion


class FailingChat(FakeChat):
    """A chat side that cannot answer at all: every request raises ``error``."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def _completion(
        self, model: str, messages: list[dict], response_format: type
    ) -> SimpleNamespace:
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
