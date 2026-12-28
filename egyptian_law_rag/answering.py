"""Answer a question from the articles that were found for it.

This is the step that reads the law. The model receives the question and the
found articles, nothing else, and has to answer in a fixed structure. That
makes the answer checkable afterwards: which articles it relied on, and
whether it found an answer at all.
"""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI
from pydantic import BaseModel, Field

from egyptian_law_rag.config import MissingApiKeyError, Settings, get_settings
from egyptian_law_rag.retrieval import SearchResult

_SYSTEM = """You answer questions about Egyptian law, using only the articles given to you.

Rules:
1. Use only the given articles. Add nothing that you remember from elsewhere.
2. If the articles do not contain the answer, set "found" to false and say so in one \
sentence. Never guess.
3. Answer in the language of the question: English for an English question, clear simple \
formal Arabic for a question in formal or Egyptian Arabic.
4. Give numbers, time limits and conditions exactly as the articles state them. Do not \
round, and do not infer what the articles do not say.
5. Name every article you rely on inside the answer, for example (المادة 124) or \
(Article 124), and put its label in "cited".
6. Every article says whether its law is in force. A repealed or superseded law is not \
the current law. When a current article and an old one cover the same point, answer \
from the current one, and mention the older rule only to point out that it changed.
7. Be direct: start with the answer, then the conditions and exceptions. You explain the \
law, you do not give legal advice; say that in one short sentence at the end."""

# How the status of a law is described to the model.
_STATUS = {
    "in_force": "in force",
    "repealed": "repealed, no longer in force",
    "superseded": "superseded by a later text",
}


class Answer(BaseModel):
    """The shape the model has to answer in."""

    found: bool = Field(description="True if the given articles contain the answer.")
    answer: str = Field(
        description="The answer, in the language of the question. "
        "When found is false: one sentence saying that the articles do not cover it."
    )
    cited: list[int] = Field(
        description="Labels of the articles the answer relies on, most important first. "
        "Empty when found is false."
    )


@dataclass(frozen=True)
class Response:
    answer: str
    found: bool
    sources: list[SearchResult]  # the cited articles, in the order they were cited
    messages: list[dict]  # exactly what was sent to the model
    model: str
    prompt_tokens: int
    completion_tokens: int


class RefusalError(RuntimeError):
    """The model declined to answer in the required structure."""


def build_messages(question: str, results: list[SearchResult]) -> list[dict]:
    """What goes to the model: the rules, then the question with the labelled articles."""
    blocks = []
    for result in results:
        chunk = result.chunk
        lines = [
            f"[{result.rank}] {chunk.citation_ar} ({chunk.citation_en})",
            f"Law status: {_STATUS.get(chunk.law_status, chunk.law_status)}",
        ]
        if chunk.chapter:
            lines.append(chunk.chapter)
        lines.append(chunk.text)
        blocks.append("\n".join(lines))
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nArticles:\n\n" + "\n\n".join(blocks)},
    ]


class Answerer:
    """Asks the chat model, and turns its structured answer into a response."""

    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        if not settings.openai_api_key:
            raise MissingApiKeyError(
                "No OpenAI key found. Copy .env.example to .env in the project folder "
                "and put your key in it (see README)."
            )
        self.model = settings.chat_model
        self._client = client or OpenAI(api_key=settings.openai_api_key)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def answer(self, question: str, results: list[SearchResult]) -> Response:
        messages = build_messages(question, results)
        completion = self._client.chat.completions.parse(
            model=self.model, messages=messages, response_format=Answer
        )
        self.calls += 1
        usage = completion.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

        message = completion.choices[0].message
        if message.refusal or message.parsed is None:
            raise RefusalError(message.refusal or "The model returned no structured answer.")
        return Response(
            answer=message.parsed.answer,
            found=message.parsed.found,
            sources=_cited(message.parsed, results),
            messages=messages,
            model=completion.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def _cited(answer: Answer, results: list[SearchResult]) -> list[SearchResult]:
    """The articles the answer cites, in its order. A label it invented is dropped."""
    if not answer.found:
        return []
    by_label = {result.rank: result for result in results}
    return [by_label[label] for label in dict.fromkeys(answer.cited) if label in by_label]


def open_answerer(settings: Settings | None = None) -> Answerer:
    """The answerer the commands use."""
    return Answerer(settings or get_settings())
