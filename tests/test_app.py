"""The web interface: what it does with a question, and one request through its own server."""

import gradio as gr
import pytest
from gradio_client import Client

from egyptian_law_rag import app
from egyptian_law_rag.answering import Answerer
from egyptian_law_rag.config import Settings
from egyptian_law_rag.index import fill_store
from egyptian_law_rag.retrieval import Retriever
from egyptian_law_rag.vector_store import VectorStore

LEAVE = dict(
    id="labour-14-2025/annexed/47", article=47, text="لكل عامل حق في إجازة سنوية بأجر كامل"
)
SCHOOL = dict(
    id="constitution-2014/main/19",
    law_id="constitution-2014",
    law_title_ar="دستور جمهورية مصر العربية",
    law_title_en="Constitution of Egypt (2014 text)",
    law_number=None,
    section="constitution",
    law_status="superseded",
    part="main",
    article=19,
    chapter="",
    text="التعليم حق لكل مواطن",
)


def build(tmp_path, make_chunk, overlap_embedder, fake_chat, specs=(LEAVE, SCHOOL)):
    store = VectorStore(tmp_path / "db", "test")
    fill_store([make_chunk(**spec) for spec in specs], overlap_embedder, store)
    retriever = Retriever(overlap_embedder, store, k=3)
    return retriever, Answerer(Settings(openai_api_key="k"), fake_chat)


def test_the_sections_come_from_the_registry():
    choices = app.section_choices()

    assert choices[0] == (app.ALL_SECTIONS_LABEL, "all")
    assert [value for _, value in choices[1:]] == ["constitution", "work"]
    assert "الدستور · Constitution" in [label for label, _ in choices]


def test_an_answer_comes_back_with_its_sources(tmp_path, make_chunk, overlap_embedder, fake_chat):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)

    answer, info, sources = app.ask(retriever, answerer, "  إجازة سنوية  ", "all")

    assert '<p dir="auto">واحد وعشرون يومًا (المادة 124).</p>' in answer
    assert "تم العثور على إجابة" in info
    assert "1,000 tokens in, 50 out" in info
    assert sources.count('class="law-card"') == 1
    assert "المادة 47" in sources
    # The model saw the question without the spaces around it.
    assert fake_chat.requests[0][1][1]["content"].startswith("Question: إجازة سنوية\n")


def test_a_section_limits_the_articles_the_model_is_given(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)

    _, info, sources = app.ask(retriever, answerer, "حق", "constitution")

    assert "دستور جمهورية مصر العربية، المادة 19" in sources
    assert "قانون العمل رقم 14" not in sources
    assert "المواد التي استند إليها: 1" in info


def test_an_empty_question_is_refused_before_the_model_is_called(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)

    with pytest.raises(gr.Error, match="Type a question first"):
        app.ask(retriever, answerer, "   ", "all")

    assert fake_chat.requests == []


def test_the_interface_answers_a_request_through_its_own_server(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)
    demo = app.build_demo(retriever, answerer)
    demo.launch(prevent_thread_lock=True, quiet=True)
    try:
        answer, info, sources = Client(demo.local_url).predict(
            "إجازة سنوية", "all", api_name="/ask"
        )
    finally:
        demo.close()

    assert '<p dir="auto">واحد وعشرون يومًا (المادة 124).</p>' in answer
    assert "تم العثور على إجابة" in info
    assert 'class="law-card"' in sources
