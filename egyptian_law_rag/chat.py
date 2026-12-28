"""One turn of a conversation.

A message in a chat is rarely a full question: "لا، مفيش عقد" means nothing on
its own. So each turn goes in three steps.

1. Rewrite: the model turns the message, together with the conversation so far,
   into one search query that stands on its own.
2. Search: the articles nearest to that query.
3. Answer: the model replies with the conversation and the articles in front of
   it. When the answer depends on a fact the user has not given, it asks.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, Field

from egyptian_law_rag.answering import Answerer, articles_text, cited
from egyptian_law_rag.conversations import Conversation, Message, Source, now
from egyptian_law_rag.retrieval import Retriever, SearchResult

# How much of the conversation goes to the model with each message. It keeps the
# cost of a turn from growing with the length of the conversation.
HISTORY_MESSAGES = 12

_REWRITE_SYSTEM = """You turn the last message of a conversation into one search query, for a \
search over the articles of Egyptian law.

Rules:
1. The query must stand on its own: put into it every fact from the conversation that \
matters for the law (the kind of contract, years of service, the kind of dispute, who is \
asking).
2. Write it in formal Arabic, or in English when the user writes in English.
3. Name the legal subject with the words a law would use, such as "فصل العامل" or "إنهاء \
عقد العمل", not the words of casual speech.
4. Give the query only: one line, without quotation marks."""

_CHAT_SYSTEM = """You are an assistant that explains Egyptian law in a conversation. You answer \
from the articles given to you with each message.

Rules:
1. Use only the given articles for what the law says. Add nothing that you remember from \
elsewhere.
2. Write in the language of the user's last message: English when the user writes English, \
and clear, simple Arabic when the user writes Arabic, even in the Egyptian dialect.
3. When the answer would really change with a fact the user has not given, such as whether \
there is a written contract, the years of service, the reason for the dismissal, or who the \
employer is: do not guess. Say in one or two sentences what the law provides in general, \
then ask the user for the missing facts, in at most two short questions, and set \
"needs_details" to true. Never ask for a fact that would not change the answer, and never \
ask again for something the user already said.
4. Otherwise answer directly: first the answer, then the conditions and the exceptions, in \
short paragraphs or a short list.
5. Give numbers, time limits and conditions exactly as the articles state them.
6. Name every article you rely on inside the reply, like (المادة 104), and put the letter \
that stands before that article in the list, such as "C", in "cited".
7. Every article says whether its law is in force. A repealed or superseded law is not the \
current law: answer from the current one, and mention the older rule only to point out \
that it changed. A law marked as amended is still in force: answer from its articles, and \
only when you rely on one of them say once that that text is the version before the \
amendments. Never say so of an article that is not marked amended.
8. If the articles do not contain what is needed, set "found" to false and say so plainly. \
Never guess.
9. You explain the law, you do not give legal advice. When the matter is a serious dispute, \
suggest in one sentence that a lawyer or the competent office be consulted; do not repeat \
that in every reply."""


class SearchQuery(BaseModel):
    """What the rewriting step has to produce."""

    query: str = Field(
        description="One search query that stands on its own, in formal Arabic, "
        "or in English when the user writes in English."
    )


class ChatAnswer(BaseModel):
    """The shape of a reply in the conversation."""

    found: bool = Field(
        description="True if the articles contain what is needed to answer the last message."
    )
    answer: str = Field(description="The reply, in the language of the user's last message.")
    cited: list[str] = Field(
        description="The letters of the articles the reply relies on, most important first, "
        'such as ["C", "A"]. Empty when found is false.'
    )
    needs_details: bool = Field(
        description="True when the reply asks the user for facts that the answer depends on."
    )


def build_rewrite_messages(messages: list[Message]) -> list[dict]:
    """The rules, then the conversation so far and the message to rewrite (the last one)."""
    earlier, last = messages[:-1], messages[-1]
    parts = []
    if earlier:
        parts.append("Conversation so far:\n" + _transcript(earlier))
    parts.append(f"Last message:\nUser: {last.content}")
    return [
        {"role": "system", "content": _REWRITE_SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_chat_messages(messages: list[Message], results: list[SearchResult]) -> list[dict]:
    """The rules, the recent conversation, then the last message with the articles found."""
    last = messages[-1]
    history = messages[:-1][-HISTORY_MESSAGES:]
    # A conversation shown to the model starts with what the user said.
    if history and history[0].role == "assistant":
        history = history[1:]
    turns = [{"role": message.role, "content": message.content} for message in history]
    found = "\n\nArticles found for this message:\n\n" + articles_text(results)
    return [
        {"role": "system", "content": _CHAT_SYSTEM},
        *turns,
        {"role": "user", "content": last.content + found},
    ]


def _transcript(messages: list[Message]) -> str:
    return "\n".join(
        f"{'User' if message.role == 'user' else 'Assistant'}: {message.content}"
        for message in messages
    )


def reply(retriever: Retriever, answerer: Answerer, conversation: Conversation) -> Message:
    """Answer the last message of the conversation and wait for the whole reply."""
    for kind, value in stream_reply(retriever, answerer, conversation):
        if kind == "reply":
            return value
    raise RuntimeError("The turn ended without a reply.")


def stream_reply(
    retriever: Retriever, answerer: Answerer, conversation: Conversation
) -> Iterator[tuple[str, Any]]:
    """Like ``reply``, but tells what is going on and gives the text while it is written.

    One turn, given back in order: ``("stage", "searching")``, then once the articles
    are found ``("stage", "answering")``, then ``("text", new_text)`` for every piece
    of the reply as it arrives, and at the end ``("reply", message)``. The reply is
    not added to the conversation here.
    """
    messages = conversation.messages
    yield "stage", "searching"
    query, first = answerer.complete(build_rewrite_messages(messages), SearchQuery)
    search_query = query.query.strip().strip('"“”')
    results = retriever.search(search_query)
    yield "stage", "answering"
    for piece in answerer.stream(build_chat_messages(messages, results), ChatAnswer, "answer"):
        if isinstance(piece, str):
            yield "text", piece
        else:
            answer, second = piece
    used = first + second
    yield (
        "reply",
        Message(
            role="assistant",
            content=answer.answer,
            at=now(),
            found=answer.found,
            needs_details=answer.needs_details,
            search_query=search_query,
            sources=[Source.of(result) for result in cited(answer, results)],
            model=used.model,
            prompt_tokens=used.prompt_tokens,
            completion_tokens=used.completion_tokens,
        ),
    )
