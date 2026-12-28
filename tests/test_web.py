"""The server behind the chat interface, from the outside."""

import json
import threading
import time

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import APIError

from egyptian_law_rag import web
from egyptian_law_rag.answering import Answerer
from egyptian_law_rag.chat import ChatAnswer, SearchQuery
from egyptian_law_rag.config import Settings
from egyptian_law_rag.conversations import ConversationStore
from egyptian_law_rag.index import fill_store
from egyptian_law_rag.retrieval import Retriever
from egyptian_law_rag.vector_store import VectorStore

LEAVE = dict(
    id="labour-14-2025/annexed/47", article=47, text="لكل عامل حق في إجازة سنوية بأجر كامل"
)

REPLY = {
    "found": True,
    "answer": "واحد وعشرون يومًا (المادة 47).",
    "cited": ["A"],
    "needs_details": False,
}


@pytest.fixture
def client(tmp_path, make_chunk, overlap_embedder, fake_chat):
    store = VectorStore(tmp_path / "db", "test")
    fill_store([make_chunk(**LEAVE)], overlap_embedder, store)
    fake_chat.by_schema = {SearchQuery: {"query": "الإجازة السنوية"}, ChatAnswer: REPLY}
    app = web.create_app(
        retriever=Retriever(overlap_embedder, store, k=3),
        answerer=Answerer(Settings(openai_api_key="k"), fake_chat),
        conversations=ConversationStore(tmp_path / "chats"),
        frontend_dist=tmp_path / "not-built",
    )
    with TestClient(app) as opened:
        opened.fake_chat = fake_chat
        yield opened


def start(client) -> str:
    return client.post("/api/conversations").json()["id"]


def test_a_conversation_is_started_listed_and_shown_empty(client):
    created = client.post("/api/conversations")

    assert created.status_code == 201
    conversation = created.json()
    assert len(conversation["id"]) == 8
    assert conversation["messages"] == []
    assert client.get("/api/conversations").json() == [
        {
            "id": conversation["id"],
            "title": "",
            "updated_at": conversation["updated_at"],
            "message_count": 0,
        }
    ]
    assert client.get(f"/api/conversations/{conversation['id']}").json() == conversation


def test_a_message_is_answered_and_both_are_kept(client):
    conversation_id = start(client)

    sent = client.post(
        f"/api/conversations/{conversation_id}/messages", json={"content": "إجازة سنوية"}
    )

    assert sent.status_code == 200
    reply = sent.json()
    assert reply["role"] == "assistant"
    assert reply["content"] == REPLY["answer"]
    assert reply["found"] is True and reply["needs_details"] is False
    assert reply["search_query"] == "الإجازة السنوية"
    assert reply["prompt_tokens"] == 2000 and reply["completion_tokens"] == 100
    assert [source["citation_ar"] for source in reply["sources"]] == [
        "قانون العمل رقم 14 لسنة 2025، المادة 47"
    ]

    kept = client.get(f"/api/conversations/{conversation_id}").json()
    assert [(message["role"], message["content"]) for message in kept["messages"]] == [
        ("user", "إجازة سنوية"),
        ("assistant", REPLY["answer"]),
    ]
    assert [item["title"] for item in client.get("/api/conversations").json()] == ["إجازة سنوية"]


def test_the_conversation_is_remembered_from_one_message_to_the_next(client):
    conversation_id = start(client)
    address = f"/api/conversations/{conversation_id}/messages"
    client.post(address, json={"content": "دلوقتي أنا مديري رفدني، أعمل إيه؟"})
    client.post(address, json={"content": "لأ، مفيش عقد"})

    # The third request to the model is the rewrite of the second message, and it
    # carries what was said before.
    rewrite = client.fake_chat.requests[2][1][1]["content"]
    assert rewrite.startswith("Conversation so far:\nUser: دلوقتي أنا مديري رفدني، أعمل إيه؟")
    assert rewrite.endswith("Last message:\nUser: لأ، مفيش عقد")


def test_an_unknown_conversation_is_not_found(client):
    assert client.get("/api/conversations/ffffffff").status_code == 404
    address = "/api/conversations/ffffffff/messages"
    assert client.post(address, json={"content": "سؤال"}).status_code == 404
    assert client.delete("/api/conversations/ffffffff").status_code == 404
    assert (
        client.post("/api/conversations/not-an-id/messages", json={"content": "س"}).status_code
        == 404
    )


def test_messages_that_say_nothing_are_refused(client):
    conversation_id = start(client)
    address = f"/api/conversations/{conversation_id}/messages"

    assert client.post(address, json={"content": "   "}).status_code == 422
    assert client.post(address, json={"content": ""}).status_code == 422
    assert client.post(address, json={"content": "س" * 4001}).status_code == 422
    assert client.fake_chat.requests == []
    assert client.get(f"/api/conversations/{conversation_id}").json()["messages"] == []


def test_nothing_is_kept_when_the_model_declines_to_answer(client):
    conversation_id = start(client)
    client.fake_chat.refusal = "I cannot help with that."

    sent = client.post(f"/api/conversations/{conversation_id}/messages", json={"content": "سؤال"})

    assert sent.status_code == 502
    assert "declined to answer" in sent.json()["detail"]
    assert client.get(f"/api/conversations/{conversation_id}").json()["messages"] == []


def test_when_the_model_cannot_be_reached_the_reason_is_passed_on(client, monkeypatch):
    conversation_id = start(client)

    def unreachable(*arguments, **keywords):
        request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
        raise APIError("Rate limit reached for requests", request, body=None)

    monkeypatch.setattr(client.fake_chat.chat.completions, "parse", unreachable)

    sent = client.post(f"/api/conversations/{conversation_id}/messages", json={"content": "سؤال"})

    assert sent.status_code == 502
    assert "The request to the model failed" in sent.json()["detail"]
    assert "Rate limit reached" in sent.json()["detail"]
    assert client.get(f"/api/conversations/{conversation_id}").json()["messages"] == []


def pieces_of(text: str) -> list[tuple[str, dict]]:
    """The pieces of a streamed reply, as (kind, data)."""
    return [
        (lines[0][len("event: ") :], json.loads(lines[1][len("data: ") :]))
        for lines in (frame.split("\n") for frame in text.split("\n\n") if frame)
    ]


def test_a_reply_is_streamed_while_it_is_written(client):
    conversation_id = start(client)
    client.fake_chat.piece_size = 5

    sent = client.post(
        f"/api/conversations/{conversation_id}/stream", json={"content": "إجازة سنوية"}
    )

    assert sent.status_code == 200
    assert sent.headers["content-type"].startswith("text/event-stream")
    # The Arabic travels as Arabic, not as codes, so that a piece is a word and not a line.
    assert "واحد وعشرون" in sent.text
    pieces = pieces_of(sent.text)
    kinds = [kind for kind, _ in pieces]
    # The two steps, then the text in pieces, then the whole reply with its sources.
    assert kinds[:2] == ["stage", "stage"] and kinds[-1] == "message"
    assert kinds[2:-1] == ["text"] * (len(pieces) - 3)
    assert [data for kind, data in pieces if kind == "stage"] == [
        {"stage": "searching"},
        {"stage": "answering"},
    ]
    texts = [data["text"] for kind, data in pieces if kind == "text"]
    assert all(texts) and "".join(texts) == REPLY["answer"]
    reply = pieces[-1][1]
    assert reply["role"] == "assistant" and reply["content"] == REPLY["answer"]
    assert reply["search_query"] == "الإجازة السنوية"
    assert reply["found"] is True and reply["needs_details"] is False
    assert [source["citation_ar"] for source in reply["sources"]] == [
        "قانون العمل رقم 14 لسنة 2025، المادة 47"
    ]
    assert (reply["prompt_tokens"], reply["completion_tokens"]) == (2000, 100)

    kept = client.get(f"/api/conversations/{conversation_id}").json()
    assert [(message["role"], message["content"]) for message in kept["messages"]] == [
        ("user", "إجازة سنوية"),
        ("assistant", REPLY["answer"]),
    ]
    assert [item["title"] for item in client.get("/api/conversations").json()] == ["إجازة سنوية"]


def test_a_refusal_during_the_stream_is_an_error_piece_and_nothing_is_kept(client, monkeypatch):
    conversation_id = start(client)
    fake = client.fake_chat
    original = fake.chat.completions.stream

    def refusing(model, messages, response_format, **extra):
        # The rewriting went well; the model refuses to write the reply.
        fake.refusal = "I cannot help with that."
        return original(model, messages, response_format, **extra)

    monkeypatch.setattr(fake.chat.completions, "stream", refusing)

    sent = client.post(f"/api/conversations/{conversation_id}/stream", json={"content": "سؤال"})

    pieces = pieces_of(sent.text)
    assert [kind for kind, _ in pieces] == ["stage", "stage", "error"]
    assert pieces[-1][1] == {"detail": "The model declined to answer: I cannot help with that."}
    assert client.get(f"/api/conversations/{conversation_id}").json()["messages"] == []


def test_when_the_model_cannot_be_reached_midway_the_stream_says_so(client, monkeypatch):
    conversation_id = start(client)

    def unreachable(*arguments, **keywords):
        request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
        raise APIError("Rate limit reached for requests", request, body=None)

    monkeypatch.setattr(client.fake_chat.chat.completions, "stream", unreachable)

    sent = client.post(f"/api/conversations/{conversation_id}/stream", json={"content": "سؤال"})

    pieces = pieces_of(sent.text)
    # The first step went well (the rewriting); the request failed in the second.
    assert [kind for kind, _ in pieces] == ["stage", "stage", "error"]
    assert "Rate limit reached" in pieces[-1][1]["detail"]
    assert client.get(f"/api/conversations/{conversation_id}").json()["messages"] == []


def test_a_message_that_cannot_be_answered_is_refused_before_anything_is_streamed(client):
    assert (
        client.post("/api/conversations/ffffffff/stream", json={"content": "س"}).status_code == 404
    )
    assert (
        client.post("/api/conversations/not-an-id/stream", json={"content": "س"}).status_code == 404
    )
    conversation_id = start(client)
    address = f"/api/conversations/{conversation_id}/stream"

    assert client.post(address, json={"content": "   "}).status_code == 422
    assert client.post(address, json={"content": "س" * 4001}).status_code == 422
    assert client.fake_chat.requests == []
    assert client.get(f"/api/conversations/{conversation_id}").json()["messages"] == []


def test_a_message_that_waited_for_another_to_be_answered_sees_that_answer(client, monkeypatch):
    # Two tabs, or a script beside the page: the second message reaches the server while
    # the first is still being answered.
    conversation_id = start(client)
    address = f"/api/conversations/{conversation_id}/stream"
    fake = client.fake_chat
    writing = threading.Event()  # the first reply is being written
    release = threading.Event()
    original = fake.chat.completions.stream

    def slow_stream(model, messages, response_format, **extra):
        if messages[-1]["content"].startswith("السؤال الأول"):
            writing.set()
            assert release.wait(5)
        return original(model, messages, response_format, **extra)

    monkeypatch.setattr(fake.chat.completions, "stream", slow_stream)
    answers = []

    def send(content):
        answers.append(client.post(address, json={"content": content}))

    first = threading.Thread(target=send, args=("السؤال الأول",))
    first.start()
    assert writing.wait(5)
    second = threading.Thread(target=send, args=("السؤال الثاني",))
    second.start()
    time.sleep(0.3)  # the second message has reached the server and waits there
    release.set()
    first.join(10)
    second.join(10)

    assert [answer.status_code for answer in answers] == [200, 200]
    kept = client.get(f"/api/conversations/{conversation_id}").json()["messages"]
    # Both exchanges are kept. Saving the second must not have erased the first.
    assert [(message["role"], message["content"]) for message in kept] == [
        ("user", "السؤال الأول"),
        ("assistant", REPLY["answer"]),
        ("user", "السؤال الثاني"),
        ("assistant", REPLY["answer"]),
    ]
    # The second turn was answered knowing the first: its rewriting saw the conversation.
    rewrite = fake.requests[2][1][1]["content"]
    assert rewrite.startswith("Conversation so far:\nUser: السؤال الأول\nAssistant:")


def test_a_conversation_can_be_deleted(client):
    conversation_id = start(client)
    client.post(f"/api/conversations/{conversation_id}/messages", json={"content": "سؤال"})

    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 204
    assert client.get("/api/conversations").json() == []
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404


def test_the_front_end_is_served_when_it_has_been_built(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<h1>Built page</h1>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok')", encoding="utf-8")
    app = web.create_app(
        retriever=_never_used(),
        answerer=_never_used(),
        conversations=ConversationStore(tmp_path / "c"),
        frontend_dist=dist,
    )
    with TestClient(app) as client:
        assert "<h1>Built page</h1>" in client.get("/").text
        assert client.get("/assets/app.js").status_code == 200


def test_before_the_front_end_is_built_the_page_says_how_to_build_it(client):
    page = client.get("/").text
    assert "has not been built yet" in page
    assert "npm run build" in page


def _never_used():
    class NeverUsed:
        def __getattr__(self, name):
            raise AssertionError("the model and the index are not needed for the page")

    return NeverUsed()
