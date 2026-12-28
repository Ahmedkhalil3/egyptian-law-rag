"""A turn of a conversation: rewriting, searching, and answering with what was said before."""

from egyptian_law_rag import chat
from egyptian_law_rag.answering import Answerer
from egyptian_law_rag.chat import (
    HISTORY_MESSAGES,
    ChatAnswer,
    SearchQuery,
    build_chat_messages,
    build_rewrite_messages,
)
from egyptian_law_rag.config import Settings
from egyptian_law_rag.conversations import Conversation, Message
from egyptian_law_rag.index import fill_store
from egyptian_law_rag.retrieval import Retriever, SearchResult
from egyptian_law_rag.vector_store import VectorStore

DISMISS = dict(
    id="labour-14-2025/annexed/104",
    article=104,
    text="لا يجوز فصل العامل إلا وفق الأحكام المقررة في هذا القانون",
)
CONTRACT = dict(
    id="labour-14-2025/annexed/34", article=34, text="يكون عقد العمل مكتوبًا ومعطًى للعامل نسخة منه"
)

QUERY = {"query": "فصل العامل وليس له عقد مكتوب"}
ASK_BACK = {"found": True, "answer": "كاتب عقد ولا لأ؟", "cited": [], "needs_details": True}
ANSWER = {
    "found": True,
    "answer": "لا يجوز فصل العامل إلا وفق الأحكام (المادة 104).",
    "cited": ["A"],
    "needs_details": False,
}


def build(tmp_path, make_chunk, overlap_embedder, fake_chat):
    store = VectorStore(tmp_path / "db", "test")
    fill_store([make_chunk(**DISMISS), make_chunk(**CONTRACT)], overlap_embedder, store)
    fake_chat.by_schema = {SearchQuery: QUERY, ChatAnswer: ANSWER}
    return Retriever(overlap_embedder, store, k=2), Answerer(
        Settings(openai_api_key="k"), fake_chat
    )


def conversation_with(*contents: str, start_with="user") -> Conversation:
    """A conversation of alternating turns, ending with the user."""
    conversation = Conversation(id="00000000", created_at="2025-01-01T00:00:00+00:00")
    first = 0 if start_with == "user" else 1
    for index, content in enumerate(contents):
        if (index + first) % 2:
            conversation.add(
                Message(role="assistant", content=content, at="2025-01-02T00:00:00+00:00")
            )
        else:
            conversation.add(Message.user(content))
    return conversation


def test_the_first_message_is_rewritten_into_a_search_that_is_then_looked_up(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)
    conversation = conversation_with("دلوقتي أنا مديري رفدني، أعمل إيه؟")

    reply = chat.reply(retriever, answerer, conversation)

    # First request: the rules of rewriting, and the message on its own.
    rewriting = fake_chat.requests[0]
    assert rewriting[2] is SearchQuery
    assert "must stand on its own" in rewriting[1][0]["content"]
    assert rewriting[1][1]["content"] == "Last message:\nUser: دلوقتي أنا مديري رفدني، أعمل إيه؟"

    # Second request: the rules of the conversation, and the articles found for the rewrite.
    answering = fake_chat.requests[1]
    assert answering[2] is ChatAnswer
    last = answering[1][-1]["content"]
    assert last.startswith("دلوقتي أنا مديري رفدني، أعمل إيه؟\n\nArticles found for this message:")
    assert make_chunk(**DISMISS).text in last

    assert reply.role == "assistant"
    assert reply.content == ANSWER["answer"]
    assert reply.search_query == QUERY["query"]
    assert reply.found is True and reply.needs_details is False
    # The rewrite found the article on dismissal first, and it is the one cited.
    assert [source.id for source in reply.sources] == [DISMISS["id"]]
    assert reply.sources[0].citation_ar == "قانون العمل رقم 14 لسنة 2025، المادة 104"
    # Two calls to the model, 1,000 tokens in and 50 out each.
    assert (reply.prompt_tokens, reply.completion_tokens) == (2000, 100)
    assert reply.model == "gpt-6-luna"
    # The reply is made, not added: the caller decides.
    assert len(conversation.messages) == 1


def test_a_follow_up_carries_the_earlier_conversation_into_the_search_query(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)
    conversation = conversation_with(
        "دلوقتي أنا مديري رفدني، أعمل إيه؟", "كاتب عقد ولا لأ؟", "لأ، مفيش عقد"
    )

    chat.reply(retriever, answerer, conversation)

    sent = fake_chat.requests[0][1][1]["content"]
    assert sent == (
        "Conversation so far:\n"
        "User: دلوقتي أنا مديري رفدني، أعمل إيه؟\n"
        "Assistant: كاتب عقد ولا لأ؟\n\n"
        "Last message:\nUser: لأ، مفيش عقد"
    )
    # The last message reaches the answering step with the conversation before it.
    answering = fake_chat.requests[1][1]
    assert [message["role"] for message in answering] == ["system", "user", "assistant", "user"]


def test_the_first_message_needs_no_conversation_section():
    messages = build_rewrite_messages(conversation_with("سؤال").messages)
    assert messages[1]["content"] == "Last message:\nUser: سؤال"


def test_the_model_gets_only_the_recent_part_of_a_long_conversation(make_chunk):
    results = [SearchResult(make_chunk(**DISMISS), score=0.5, rank=1)]
    contents = [f"كلام {number}" for number in range(2 * HISTORY_MESSAGES + 3)]
    conversation = conversation_with(*contents)

    messages = build_chat_messages(conversation.messages, results)

    turns = [message["role"] for message in messages[1:-1]]
    assert turns == ["user", "assistant"] * (HISTORY_MESSAGES // 2)
    first_kept = len(contents) - 1 - HISTORY_MESSAGES
    assert f"كلام {first_kept - 1}" not in str(messages)
    assert messages[1]["content"] == f"كلام {first_kept}"
    assert messages[-1]["content"].startswith(
        f"كلام {len(contents) - 1}\n\nArticles found for this message:\n\n[A] "
    )


def test_what_the_model_gets_starts_with_the_user_even_after_a_greeting(make_chunk):
    results = [SearchResult(make_chunk(**DISMISS), score=0.5, rank=1)]
    conversation = Conversation(id="00000000", created_at="2025-01-01T00:00:00+00:00")
    conversation.add(
        Message(role="assistant", content="مرحبا، كيف أساعدك؟", at="2025-01-01T00:00:01+00:00")
    )
    conversation.add(Message.user("سؤال"))
    conversation.add(Message(role="assistant", content="جواب", at="2025-01-01T00:00:02+00:00"))
    conversation.add(Message.user("سؤال جديد"))

    messages = build_chat_messages(conversation.messages, results)

    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert "مرحبا" not in str(messages)


def test_the_rules_tell_the_model_how_and_when_to_ask_back(make_chunk):
    results = [SearchResult(make_chunk(**DISMISS), score=0.5, rank=1)]
    conversation = conversation_with("سؤال")

    system = build_chat_messages(conversation.messages, results)[0]["content"].lower()

    assert "needs_details" in system
    assert "at most two short questions" in system
    assert "never ask again for something the user already said" in system
    assert "only the given articles" in system


def test_a_reply_that_asks_for_details_says_so_and_cites_nothing(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)
    fake_chat.by_schema[ChatAnswer] = ASK_BACK
    conversation = conversation_with("دلوقتي أنا مديري رفدني، أعمل إيه؟")

    reply = chat.reply(retriever, answerer, conversation)

    assert reply.needs_details is True
    assert reply.content == "كاتب عقد ولا لأ؟"
    assert reply.sources == []


def test_quotation_marks_around_the_search_query_are_removed(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)
    fake_chat.by_schema[SearchQuery] = {"query": '  "فصل العامل"  '}

    reply = chat.reply(retriever, answerer, conversation_with("سؤال"))

    assert reply.search_query == "فصل العامل"


def test_a_turn_tells_its_step_and_gives_the_text_while_it_is_written(
    tmp_path, make_chunk, overlap_embedder, fake_chat
):
    retriever, answerer = build(tmp_path, make_chunk, overlap_embedder, fake_chat)
    fake_chat.piece_size = 5
    searched_at = []

    def search(query):
        # How many pieces of the turn had come out when the search was made.
        searched_at.append(len(events))
        return Retriever.search(retriever, query)

    retriever.search = search
    events = []
    for kind, value in chat.stream_reply(
        retriever, answerer, conversation_with("دلوقتي أنا مديري رفدني، أعمل إيه؟")
    ):
        events.append((kind, value))

    kinds = [kind for kind, _ in events]
    assert kinds[0] == "stage" and events[0] == ("stage", "searching")
    assert kinds[1] == "stage" and events[1] == ("stage", "answering")
    assert kinds[-1] == "reply" and kinds[2:-1] == ["text"] * (len(events) - 3)
    # The search was made while the first step was the one told, and nothing had come
    # out between the two steps: the turn goes search, then answer.
    assert searched_at == [1]

    texts = [value for kind, value in events if kind == "text"]
    assert all(texts) and "".join(texts) == ANSWER["answer"]

    reply = events[-1][1]
    assert reply.role == "assistant"
    assert reply.content == ANSWER["answer"]
    assert reply.search_query == QUERY["query"]
    assert [source.id for source in reply.sources] == [DISMISS["id"]]
    assert (reply.prompt_tokens, reply.completion_tokens) == (2000, 100)
    # The reply is made, not added: the caller decides.
    conversation = conversation_with("سؤال")
    list(chat.stream_reply(retriever, answerer, conversation))
    assert len(conversation.messages) == 1
