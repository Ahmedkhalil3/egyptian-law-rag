"""The server behind the chat interface.

    uv run python -m egyptian_law_rag.web      # shows the React front end on a local address

The front end in ``frontend/`` is built with React and talks to this server:
it starts conversations, sends messages, and shows the replies with their sources.
"""

from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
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

    @app.post("/api/conversations/{conversation_id}/messages")
    def send_message(conversation_id: str, new: NewMessage) -> chat.Message:
        conversation = conversations.get(conversation_id)
        if conversation is None:
            raise HTTPException(404, "There is no conversation with that id.")
        text = new.content.strip()
        if not text:
            raise HTTPException(422, "The message is empty.")
        if retriever.store.count == 0:
            raise HTTPException(
                503, "The index is empty. Build it first: uv run python -m egyptian_law_rag.index"
            )
        conversation.add(chat.Message.user(text))
        with sending:
            try:
                reply = chat.reply(retriever, answerer, conversation)
            except RefusalError as error:
                raise HTTPException(502, f"The model declined to answer: {error}") from None
            except APIError as error:
                # A failed request to OpenAI: no connection, a limit reached, a bad key.
                raise HTTPException(502, f"The request to the model failed: {error}") from None
        conversation.add(reply)
        conversations.save(conversation)
        return reply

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
