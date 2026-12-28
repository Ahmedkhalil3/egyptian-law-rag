"""The search by words: how words are read, and how BM25 ranks the articles that use them."""

from egyptian_law_rag.chunks import Chunk
from egyptian_law_rag.keywords import KeywordIndex, words


def an_article(text: str, number: int = 1, section: str = "work") -> Chunk:
    return Chunk(
        id=f"law/main/{number}",
        law_id="law",
        law_title_ar="قانون",
        law_title_en="Law",
        law_year=2020,
        section=section,
        law_status="in_force",
        part="main",
        article=number,
        text=text,
    )


def an_index(*texts: str) -> KeywordIndex:
    return KeywordIndex([an_article(text, number) for number, text in enumerate(texts, start=1)])


def top(index: KeywordIndex, query: str) -> list[str]:
    return [article for article, _ in index.search(query, 10)]


# ------------------------------------------------------------------- the words


def test_words_are_folded_so_that_spelling_variants_compare_equal():
    assert words("المادة ١٢ لسنة ٢٠٢٥، كتب") == ["الماده", "12", "لسنه", "2025", "كتب"]
    assert words("Labour Law") == ["labour", "law"]


def test_punctuation_separates_words_including_the_arabic_comma():
    # The Arabic comma is punctuation, not a word character, although it sits in the
    # Arabic block of Unicode.
    assert words("إجازة، sick-leave (بأجر) قانون/14") == [
        "اجازه",
        "sick",
        "leave",
        "باجر",
        "قانون",
        "14",
    ]


# -------------------------------------------------------------------- BM25


def test_an_article_that_shares_no_word_with_the_question_is_left_out():
    index = an_index("الشمس تشرق", "الشمس تغرب")

    assert index.search("شيء آخر تماما", 5) == []


def test_a_rare_word_counts_for_more_than_a_common_one():
    index = an_index("الشمس تشرق", "الشمس تغرب", "القمر")

    # "القمر" is in one article and "الشمس" in two, so the article with the rare word wins.
    assert top(index, "الشمس القمر") == ["law/main/3", "law/main/1", "law/main/2"]


def test_repeating_a_word_does_not_gain_without_end():
    index = an_index("شمس ماء نار", "شمس شمس شمس نار")

    once = index.search("شمس", 2)[1][1]
    thrice = index.search("شمس", 2)[0][1]

    assert thrice > once
    assert thrice < 3 * once


def test_a_long_article_is_held_back_for_being_long():
    index = an_index("قمر", "قمر " + "كلمة " * 9)

    assert top(index, "قمر") == ["law/main/1", "law/main/2"]


def test_only_the_section_asked_for_is_searched():
    chunks = [an_article("القمر", 1, "work"), an_article("القمر", 2, "constitution")]

    assert top(KeywordIndex(chunks), "القمر") == ["law/main/1", "law/main/2"]
    work = KeywordIndex(chunks).search("القمر", 5, section="constitution")

    assert [article for article, _ in work] == ["law/main/2"]


def test_at_most_the_number_asked_for_is_returned_best_first():
    index = an_index("شمس ماء", "شمس ماء نار", "شمس")

    found = index.search("شمس ماء نار", 2)

    assert [article for article, _ in found] == ["law/main/2", "law/main/1"]
    assert found[0][1] > found[1][1] > 0


def test_an_empty_index_finds_nothing():
    assert KeywordIndex([]).search("أي شيء", 5) == []
