"""What the commands do when run from the terminal, including when they cannot run."""

import pytest

from egyptian_law_rag import answer, app, embeddings, index, retrieval, search, web
from egyptian_law_rag.config import Settings
from egyptian_law_rag.index import fill_store
from egyptian_law_rag.retrieval import Retriever
from egyptian_law_rag.vector_store import VectorStore


def no_key() -> Settings:
    return Settings(openai_api_key="")


def test_search_without_a_key_stops_with_one_readable_line(monkeypatch):
    monkeypatch.setattr(search, "get_settings", no_key)

    with pytest.raises(SystemExit) as exit_info:
        search.main(["إجازة سنوية"])
    # SystemExit carrying a message prints that message, and no traceback.
    assert str(exit_info.value.code).startswith("No OpenAI key found")


def test_index_without_a_key_stops_the_same_way(monkeypatch):
    monkeypatch.setattr(index, "get_settings", no_key)

    with pytest.raises(SystemExit) as exit_info:
        index.main([])
    assert str(exit_info.value.code).startswith("No OpenAI key found")


def test_answer_without_a_key_stops_the_same_way(monkeypatch):
    monkeypatch.setattr(answer, "get_settings", no_key)

    with pytest.raises(SystemExit) as exit_info:
        answer.main(["سؤال"])
    assert str(exit_info.value.code).startswith("No OpenAI key found")


def test_the_interface_without_a_key_stops_the_same_way(monkeypatch):
    monkeypatch.setattr(app, "get_settings", no_key)

    with pytest.raises(SystemExit) as exit_info:
        app.main(["--no-browser"])
    assert str(exit_info.value.code).startswith("No OpenAI key found")


def test_the_chat_server_without_a_key_stops_the_same_way(monkeypatch):
    monkeypatch.setattr(web, "get_settings", no_key)

    with pytest.raises(SystemExit) as exit_info:
        web.main(["--no-browser"])
    assert str(exit_info.value.code).startswith("No OpenAI key found")


def test_the_chat_server_without_the_front_end_says_how_to_build_it(
    monkeypatch, tmp_path, make_chunk, overlap_embedder
):
    store = VectorStore(tmp_path / "db", "test")
    fill_store([make_chunk()], overlap_embedder, store)
    monkeypatch.setattr(web, "get_settings", lambda: Settings(openai_api_key="k"))
    monkeypatch.setattr(web, "open_retriever", lambda settings: Retriever(overlap_embedder, store))
    monkeypatch.setattr(web, "open_answerer", lambda settings: object())
    monkeypatch.setattr(web, "FRONTEND_DIST", tmp_path / "not-built")

    with pytest.raises(SystemExit) as exit_info:
        web.main(["--no-browser"])
    assert "npm run build" in str(exit_info.value.code)


def test_search_on_an_empty_index_says_how_to_build_it(monkeypatch, tmp_path):
    # A key is set, so the index is really opened; its folders point at an empty place.
    settings = Settings(openai_api_key="not-a-real-key")
    monkeypatch.setattr(search, "get_settings", lambda: settings)
    monkeypatch.setattr(retrieval, "VECTOR_DB_DIR", tmp_path / "db")
    monkeypatch.setattr(embeddings, "EMBEDDINGS_DIR", tmp_path / "vectors")

    with pytest.raises(SystemExit) as exit_info:
        search.main(["إجازة سنوية"])
    assert str(exit_info.value.code).startswith("The index is empty")
