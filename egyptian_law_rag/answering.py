"""Answer a question from the articles that were found for it.

This is the step that reads the law. The model receives the question and the
found articles, nothing else, and has to answer in a fixed structure. That
makes the answer checkable afterwards: which articles it relied on, and
whether it found an answer at all.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from openai import (
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    OpenAI,
)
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
(Article 124), and put the letter that stands before that article in the list, such as "C", \
in "cited". An answer with found set to true cites at least one article.
6. Every article says whether its law is in force. A repealed or superseded law is not \
the current law. When a current article and an old one cover the same point, answer \
from the current one, and mention the older rule only to point out that it changed. A law \
marked as amended is still in force: answer from its articles, and only when you rely on one \
of them say once that that text is the version before the amendments. Never say so of an \
article that is not marked amended.
7. Be direct: start with the answer, then the conditions and exceptions. You explain the \
law, you do not give legal advice; say that in one short sentence at the end."""

# How the status of a law is described to the model.
_STATUS = {
    "in_force": "in force",
    "repealed": "repealed, no longer in force",
    "superseded": "superseded by a later text",
    "amended": "in force, but this text is the version before later amendments",
}


def law_status_text(status: str) -> str:
    """How the status of a law is said to a model."""
    return _STATUS.get(status, status)


def text_so_far(json_text: str, field: str) -> str:
    """The text of ``field`` in a structured answer that is still arriving.

    The answer comes as JSON text, piece by piece. Until the closing quote of the
    string arrives, no JSON reader can read it, so the string is cut out by hand.
    """
    start = re.search(f'"{re.escape(field)}"\\s*:\\s*"', json_text)
    if start is None:
        return ""
    return _decoded(_until_quote(json_text[start.end() :]))


def _until_quote(rest: str) -> str:
    """The string that starts at ``rest``, up to its closing quote. A quote written as
    ``\\"`` belongs to the string. When the closing quote has not arrived: all there is."""
    backslashes = 0
    for place, character in enumerate(rest):
        if character == '"' and backslashes % 2 == 0:
            return rest[:place]
        backslashes = backslashes + 1 if character == "\\" else 0
    return rest


_LONE_AT_END = re.compile("[\ud800-\udfff]+$")


def _decoded(piece: str) -> str:
    """``piece`` with its escapes read: ``\\n`` becomes a new line, ``\\u0648`` a letter.

    An escape that is cut in half at the end, such as ``\\u06``, cannot be read yet. The
    end is cut back until the text can be read, and the missing part comes with the
    next piece.
    """
    while True:
        try:
            text = json.loads(f'"{piece}"')
            break
        except ValueError:
            cut = piece.rfind("\\")
            if cut < 0:
                return ""
            piece = piece[:cut]
    # An emoji is written as two escapes. The first alone is not a character yet, so
    # it waits for the second. (A lone one elsewhere cannot be shown; it becomes "?".)
    text = _LONE_AT_END.sub("", text)
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


class Answer(BaseModel):
    """The shape the model has to answer in."""

    found: bool = Field(description="True if the given articles contain the answer.")
    answer: str = Field(
        description="The answer, in the language of the question. "
        "When found is false: one sentence saying that the articles do not cover it."
    )
    cited: list[str] = Field(
        description="The letters of the articles the answer relies on, most important first, "
        'such as ["C", "A"]. At least one when found is true; empty when found is false.'
    )


@dataclass(frozen=True)
class Usage:
    """What one call to the model used."""

    model: str
    prompt_tokens: int
    completion_tokens: int

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            model=other.model,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


@dataclass(frozen=True)
class Response:
    answer: str
    found: bool
    sources: list[SearchResult]  # the cited articles, in the order they were cited
    messages: list[dict]  # exactly what was sent to the model
    usage: Usage

    @property
    def model(self) -> str:
        return self.usage.model

    @property
    def prompt_tokens(self) -> int:
        return self.usage.prompt_tokens

    @property
    def completion_tokens(self) -> int:
        return self.usage.completion_tokens


class RefusalError(RuntimeError):
    """The model declined to answer in the required structure."""


def article_block(result: SearchResult) -> str:
    """One article as the model sees it: its label, its citation and whether it is in force."""
    chunk = result.chunk
    lines = [
        f"[{result.label}] {chunk.citation_ar} ({chunk.citation_en})",
        f"Law status: {law_status_text(chunk.law_status)}",
    ]
    if chunk.chapter:
        lines.append(chunk.chapter)
    lines.append(chunk.text)
    return "\n".join(lines)


def articles_text(results: list[SearchResult]) -> str:
    return "\n\n".join(article_block(result) for result in results)


def build_messages(question: str, results: list[SearchResult]) -> list[dict]:
    """What goes to the model: the rules, then the question with the labelled articles."""
    return [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": f"Question: {question}\n\nArticles:\n\n" + articles_text(results),
        },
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

    def complete(self, messages: list[dict], schema: type[BaseModel]) -> tuple[Any, Usage]:
        """Send ``messages`` and get the reply back as an object of ``schema``."""
        completion = self._client.chat.completions.parse(
            model=self.model, messages=messages, response_format=schema
        )
        return self._taken(completion)

    def stream(
        self, messages: list[dict], schema: type[BaseModel], field: str
    ) -> Iterator[str | tuple[Any, Usage]]:
        """Like ``complete``, but gives the text of ``field`` back while it is written.

        Yields each new piece of that text as it arrives (a ``str``), then once
        ``(parsed, usage)``, the same as ``complete`` gives. The pieces joined together
        are the whole text of ``field``.
        """
        try:
            with self._client.chat.completions.stream(
                model=self.model,
                messages=messages,
                response_format=schema,
                # A streamed reply comes without its token counts unless they are asked for.
                stream_options={"include_usage": True},
            ) as events:
                shown = ""
                for event in events:
                    if event.type != "content.delta":
                        continue
                    text = text_so_far(event.snapshot, field)
                    if text.startswith(shown) and text != shown:
                        yield text[len(shown) :]
                        shown = text
                completion = events.get_final_completion()
        except (LengthFinishReasonError, ContentFilterFinishReasonError) as error:
            # The model was cut off: the answer would be longer than allowed, or held back.
            raise RefusalError("The model stopped before its answer was complete.") from error
        parsed, usage = self._taken(completion)
        # What came after the last piece that could be shown, such as a new line at the end.
        rest = getattr(parsed, field)[len(shown) :]
        if rest:
            yield rest
        yield parsed, usage

    def _taken(self, completion: Any) -> tuple[Any, Usage]:
        """The parsed answer of a finished call, and what the call used. Both are counted."""
        self.calls += 1
        usage = completion.usage
        used = Usage(
            model=completion.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )
        self.prompt_tokens += used.prompt_tokens
        self.completion_tokens += used.completion_tokens

        message = completion.choices[0].message
        if message.refusal or message.parsed is None:
            raise RefusalError(message.refusal or "The model returned no structured answer.")
        return message.parsed, used

    def answer(self, question: str, results: list[SearchResult]) -> Response:
        messages = build_messages(question, results)
        answer, usage = self.complete(messages, Answer)
        return Response(
            answer=answer.answer,
            found=answer.found,
            sources=cited(answer, results),
            messages=messages,
            usage=usage,
        )


def cited(answer: Answer, results: list[SearchResult]) -> list[SearchResult]:
    """The articles an answer cites, in its order. A letter that names no article is dropped."""
    if not answer.found:
        return []
    by_label = {result.label: result for result in results}
    return [by_label[label] for label in dict.fromkeys(answer.cited) if label in by_label]


def open_answerer(settings: Settings | None = None) -> Answerer:
    """The answerer the commands use."""
    return Answerer(settings or get_settings())
