"""The answering step: what the model is given, and what is done with its answer."""

import pytest
from conftest import FakeChat

from egyptian_law_rag.answering import Answer, Answerer, RefusalError, build_messages
from egyptian_law_rag.config import MissingApiKeyError, Settings
from egyptian_law_rag.retrieval import SearchResult

CURRENT = {}  # the ordinary article of make_chunk: Labour Law 14/2025, in force
OLD = dict(law_id="labour-12-2003", law_number=12, law_year=2003, law_status="repealed")


def results_from(make_chunk, *specs) -> list[SearchResult]:
    return [
        SearchResult(make_chunk(**spec), score=0.6, rank=rank)
        for rank, spec in enumerate(specs, start=1)
    ]


def answerer_with(fake_chat: FakeChat) -> Answerer:
    return Answerer(Settings(openai_api_key="k"), client=fake_chat)


def test_the_model_gets_the_rules_then_the_question_with_labelled_articles(make_chunk):
    system, user = build_messages("كم يوم الإجازة؟", results_from(make_chunk, CURRENT, OLD))

    assert system["role"] == "system"
    rules = system["content"].lower()
    assert "only the articles" in rules
    assert "egyptian arabic" in rules
    assert "repealed" in rules
    assert "never guess" in rules

    assert user["role"] == "user"
    assert user["content"].startswith("Question: كم يوم الإجازة؟\n\nArticles:\n\n[1] ")
    assert (
        "[1] قانون العمل رقم 14 لسنة 2025، المادة 113 (Labour Law No. 14 of 2025, Article 113)\n"
        "Law status: in force\n"
    ) in user["content"]
    assert (
        "[2] قانون العمل رقم 12 لسنة 2003، المادة 113 (Labour Law No. 12 of 2003, Article 113)\n"
        "Law status: repealed, no longer in force\n"
    ) in user["content"]
    # The whole article travels with its label, under the chapter it sits in.
    assert make_chunk().chapter in user["content"]
    assert make_chunk().text in user["content"]


def test_a_chapter_less_article_has_no_chapter_line(make_chunk):
    _, user = build_messages("سؤال", results_from(make_chunk, {**CURRENT, "chapter": ""}))
    assert "Law status: in force\n" + make_chunk().text in user["content"]


def test_the_answer_names_the_articles_it_relied_on_in_its_order(make_chunk, fake_chat):
    fake_chat.answer = {"found": True, "answer": "الجواب", "cited": [2, 1, 2]}
    results = results_from(make_chunk, CURRENT, OLD)

    response = answerer_with(fake_chat).answer("سؤال", results)

    assert response.found is True
    assert response.answer == "الجواب"
    assert [source.rank for source in response.sources] == [2, 1]
    assert response.model == "gpt-6-luna"
    assert (response.prompt_tokens, response.completion_tokens) == (1000, 50)
    # What was sent is kept, and the request was made as intended.
    assert response.messages == fake_chat.requests[0][1]
    assert fake_chat.requests[0][0] == "gpt-6-luna"
    assert fake_chat.requests[0][2] is Answer


def test_a_label_that_was_never_given_is_dropped(make_chunk, fake_chat):
    fake_chat.answer = {"found": True, "answer": "الجواب", "cited": [1, 7]}
    results = results_from(make_chunk, CURRENT, OLD)

    response = answerer_with(fake_chat).answer("سؤال", results)

    assert [source.rank for source in response.sources] == [1]


def test_when_the_articles_do_not_answer_the_question_nothing_is_cited(make_chunk, fake_chat):
    fake_chat.answer = {"found": False, "answer": "The articles do not cover this.", "cited": [1]}

    response = answerer_with(fake_chat).answer("سؤال", results_from(make_chunk, CURRENT))

    assert response.found is False
    assert response.sources == []


def test_tokens_add_up_over_several_calls(make_chunk, fake_chat):
    answerer = answerer_with(fake_chat)
    results = results_from(make_chunk, CURRENT)

    answerer.answer("أول سؤال", results)
    answerer.answer("ثاني سؤال", results)

    assert answerer.calls == 2
    assert (answerer.prompt_tokens, answerer.completion_tokens) == (2000, 100)
    assert len(fake_chat.requests) == 2


def test_a_refusal_is_an_error_not_an_answer(make_chunk, fake_chat):
    fake_chat.refusal = "I cannot help with that."
    answerer = answerer_with(fake_chat)

    with pytest.raises(RefusalError, match="I cannot help with that."):
        answerer.answer("سؤال", results_from(make_chunk, CURRENT))

    assert answerer.calls == 1


def test_it_refuses_to_run_without_a_key():
    with pytest.raises(MissingApiKeyError, match="No OpenAI key"):
        Answerer(Settings(openai_api_key=""), client=object())
