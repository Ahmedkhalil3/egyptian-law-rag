"""The server behind the chat interface.

    uv run python -m egyptian_law_rag.web      # shows the React front end on a local address

The front end in ``frontend/`` is built with React and talks to this server:
it starts conversations, sends messages, and shows the replies with their sources.
A reply is shown while it is written: the server passes each piece on as soon as
the model writes it.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from collections.abc import Iterator
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError
from pydantic import BaseModel, Field

from egyptian_law_rag import chat
from egyptian_law_rag.answering import Answerer, RefusalError, open_answerer
from egyptian_law_rag.config import FRONTEND_DIST, MissingApiKeyError, get_settings
from egyptian_law_rag.conversations import Conversation, ConversationStore, ConversationSummary
from egyptian_law_rag.retrieval import Retriever, open_retriever

MAX_MESSAGE_LENGTH = 4000


class NewMessage(BaseModel):
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)


def frame(event: str, data: dict) -> str:
    """One piece of a streamed reply, in the form a browser reads back (a server-sent
    event): a name for the kind of piece, then the piece as JSON."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    retriever: Retriever | None = None,
    answerer: Answerer | None = None,
    conversations: ConversationStore | None = None,
    frontend_dist: Path = FRONTEND_DIST,
) -> FastAPI:
    """The server, wired to the given pieces (the real ones by default)."""
    retriever = retriever or open_retriever()
    answerer = answerer or open_answerer()
    conversations = conversations or ConversationStore()
    # One message at a time: two at once could overwrite each other's reply.
    sending = threading.Lock()
    app = FastAPI(title="Egyptian Law RAG")

    @app.get("/api/conversations")
    def list_conversations() -> list[ConversationSummary]:
        return conversations.list()

    @app.post("/api/conversations", status_code=201)
    def start_conversation() -> Conversation:
        return conversations.create()

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation(conversation_id: str) -> Conversation:
        conversation = conversations.get(conversation_id)
        if conversation is None:
            raise HTTPException(404, "There is no conversation with that id.")
        return conversation

    @app.delete("/api/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str) -> Response:
        if not conversations.delete(conversation_id):
            raise HTTPException(404, "There is no conversation with that id.")
        return Response(status_code=204)

    def checked(conversation_id: str, text: str) -> None:
        """Refuse a message that cannot be answered, saying why. When this returns, the
        message can be answered."""
        if conversations.get(conversation_id) is None:
            raise HTTPException(404, "There is no conversation with that id.")
        if not text:
            raise HTTPException(422, "The message is empty.")
        if retriever.store.count == 0:
            raise HTTPException(
                503, "The index is empty. Build it first: uv run python -m egyptian_law_rag.index"
            )

    def started(conversation_id: str, text: str) -> Conversation:
        """The conversation as it is at this moment, with the message added to it. It is
        read again on purpose: a message that waited for another one to be answered
        must see that answer, or saving would leave it out."""
        conversation = conversations.get(conversation_id)
        if conversation is None:
            raise HTTPException(404, "There is no conversation with that id.")
        conversation.add(chat.Message.user(text))
        return conversation

    def failed(error: Exception) -> str:
        """The reason a turn failed, as the page shows it."""
        if isinstance(error, RefusalError):
            return f"The model declined to answer: {error}"
        # A failed request to OpenAI: no connection, a limit reached, a bad key.
        return f"The request to the model failed: {error}"

    @app.post("/api/conversations/{conversation_id}/messages")
    def send_message(conversation_id: str, new: NewMessage) -> chat.Message:
        """The whole reply, once it is written."""
        text = new.content.strip()
        checked(conversation_id, text)
        with sending:
            conversation = started(conversation_id, text)
            try:
                reply = chat.reply(retriever, answerer, conversation)
            except (RefusalError, APIError) as error:
                raise HTTPException(502, failed(error)) from None
            conversation.add(reply)
            conversations.save(conversation)
        return reply

    @app.post("/api/conversations/{conversation_id}/stream")
    def stream_message(conversation_id: str, new: NewMessage) -> StreamingResponse:
        """The same reply as it is written: which step the turn is on, then the text piece
        by piece, then the whole reply with its sources.

        A failure after the first piece went out cannot change the status of the answer,
        so it comes as an "error" piece, and the reply is not kept.
        """
        text = new.content.strip()
        checked(conversation_id, text)

        def pieces() -> Iterator[str]:
            with sending:
                try:
                    conversation = started(conversation_id, text)
                    for kind, value in chat.stream_reply(retriever, answerer, conversation):
                        if kind == "reply":
                            # Kept before it is told: a page that closes at this moment
                            # still finds the reply in its conversation.
                            conversation.add(value)
                            conversations.save(conversation)
                            yield frame("message", value.model_dump())
                        elif kind == "text":
                            yield frame("text", {"text": value})
                        else:
                            yield frame("stage", {"stage": value})
                except (RefusalError, APIError) as error:
                    yield frame("error", {"detail": failed(error)})

        return StreamingResponse(
            pieces(),
            media_type="text/event-stream",
            # Nothing between the server and the page may hold the pieces back.
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if (frontend_dist / "index.html").exists():
        # Everything the front end was built to: the page, its scripts and its styles.
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
    else:

        @app.get("/", include_in_schema=False)
        def no_frontend() -> HTMLResponse:
            return HTMLResponse(
                "<h1>The front end has not been built yet</h1>"
                "<p>In the project folder, run:</p>"
                "<pre>cd frontend\nnpm install\nnpm run build</pre>"
            )

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show the chat interface.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)

    try:
        retriever = open_retriever(get_settings())
        answerer = open_answerer(get_settings())
    except MissingApiKeyError as error:
        # One readable line instead of a traceback.
        raise SystemExit(str(error)) from None
    if retriever.store.count == 0:
        raise SystemExit(
            "The index is empty. Build it first: uv run python -m egyptian_law_rag.index"
        )
    if not (FRONTEND_DIST / "index.html").exists():
        raise SystemExit(
            "The front end has not been built yet. In the project folder, run:\n"
            "  cd frontend\n  npm install\n  npm run build"
        )
    address = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(address,)).start()
    try:
        uvicorn.run(create_app(retriever, answerer), host="127.0.0.1", port=args.port)
    except SystemExit:
        raise SystemExit(
            f"Could not start on port {args.port}; another program may be using it. "
            f"Try: --port {args.port + 1}"
        ) from None


if __name__ == "__main__":
    main()
