from egyptian_law_rag.conversations import ConversationStore, Message, title_of


def test_a_conversation_is_created_empty_and_listed(tmp_path):
    store = ConversationStore(tmp_path / "chats")

    conversation = store.create()

    assert store.get(conversation.id) == conversation
    assert store.get("does-not-exist") is None
    assert store.get("../laws") is None  # an id is never treated as a path
    assert store.list() == [conversation.summary()]
    assert conversation.messages == []
    assert conversation.title == ""


def test_messages_are_kept_and_the_first_one_becomes_the_title(tmp_path):
    store = ConversationStore(tmp_path / "chats")
    conversation = store.create()

    conversation.add(Message.user("دلوقتي أنا مديري رفدني، أعمل إيه؟"))
    conversation.add(
        Message(role="assistant", content="كاتب عقد ولا لأ؟", at=conversation.updated_at)
    )
    conversation.add(Message.user("لأ"))
    store.save(conversation)

    kept = store.get(conversation.id)
    assert [message.content for message in kept.messages] == [
        "دلوقتي أنا مديري رفدني، أعمل إيه؟",
        "كاتب عقد ولا لأ؟",
        "لأ",
    ]
    assert kept.title == "دلوقتي أنا مديري رفدني، أعمل إيه؟"
    assert kept.summary().message_count == 3


def test_the_most_recently_used_conversation_comes_first(tmp_path):
    store = ConversationStore(tmp_path / "chats")
    older, newer = store.create(), store.create()
    newer.add(Message.user("أحدث"))
    older.add(Message.user("أقدم"))
    older.messages[0].at = "2020-01-01T00:00:00+00:00"
    older.updated_at = older.messages[0].at
    store.save(older)
    store.save(newer)

    assert [item.id for item in store.list()] == [newer.id, older.id]


def test_a_long_first_message_makes_a_short_title():
    assert len(title_of("س" * 100)) == 48
    assert title_of("س" * 100).endswith("…")
    assert title_of("  سؤال\n  على سطرين  ") == "سؤال على سطرين"


def test_deleting_removes_the_conversation_once(tmp_path):
    store = ConversationStore(tmp_path / "chats")
    conversation = store.create()

    assert store.delete(conversation.id) is True
    assert store.delete(conversation.id) is False
    assert store.get(conversation.id) is None
    assert list((tmp_path / "chats").iterdir()) == []


def test_a_file_that_is_not_a_conversation_is_left_alone_and_skipped(tmp_path):
    store = ConversationStore(tmp_path / "chats")
    conversation = store.create()
    (tmp_path / "chats" / "broken.json").write_text("{not json", encoding="utf-8")

    assert [item.id for item in store.list()] == [conversation.id]
    assert (tmp_path / "chats" / "broken.json").exists()


def test_saving_leaves_no_half_written_file_behind(tmp_path):
    directory = tmp_path / "chats"
    store = ConversationStore(directory)
    conversation = store.create()
    conversation.add(Message.user("سؤال"))
    store.save(conversation)
    store.save(conversation)

    assert sorted(path.name for path in directory.iterdir()) == [f"{conversation.id}.json"]
