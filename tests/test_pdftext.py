from collections import Counter

import pytest

from egyptian_law_rag.pdftext import clean_line, repair_broken_words, strip_running_lines

BODIES = [
    "نص أول.",
    "نص ثان.",
    "نص ثالث.",
    "نص رابع.",
    "نص خامس.",
    "نص سادس.",
    "نص سابع.",
    "نص ثامن.",
]


def test_running_header_with_a_moving_page_number_is_dropped():
    # The gazette header carries the page number: first on even pages, last on odd ones.
    pages = []
    for number, body in enumerate(BODIES, start=1):
        header = "الجريدة الرسمية – العدد 18 (تابع)"
        header = f"{number} {header}" if number % 2 == 0 else f"{header} {number}"
        pages.append([header, body, str(number)])
    kept, removed = strip_running_lines(pages)
    assert kept == BODIES
    assert len(removed) == 16


def test_article_markers_near_the_page_edge_are_never_dropped():
    # Markers repeat on every page too, so they must be protected from the rule above.
    pages = [[f"مادة ({number})", body] for number, body in enumerate(BODIES, start=1)]
    kept, removed = strip_running_lines(pages)
    assert removed == []
    assert kept == [line for page in pages for line in page]


def test_lines_that_do_not_repeat_are_kept():
    pages = [["عنوان مختلف", "نص."], ["عنوان آخر", "نص."]]
    kept, removed = strip_running_lines(pages)
    assert removed == []
    assert kept == ["عنوان مختلف", "نص.", "عنوان آخر", "نص."]


@pytest.mark.parametrize(
    ("broken", "whole"),
    [
        ("وفق ا لأحكام", "وفقا لأحكام"),  # the alef ends the word before it
        ("يوم ا من تاريخ", "يوما من تاريخ"),
        ("ف ى الدعوى", "فى الدعوى"),  # so does the alef maqsura
        ("الت ى تكون", "التى تكون"),
        ("سبع ة أيام", "سبعة أيام"),
        (": ي حظر تشغيل", ": يحظر تشغيل"),  # the ya starts the word after it
        ("التي ي ذهب", "التي يذهب"),  # "التي" is already whole, so the ya is not its ending
        ("الت ي ذهب", "التي ذهب"),  # here the ya completes "التي"
    ],
)
def test_split_letters_rejoin_their_word(broken, whole):
    assert repair_broken_words(broken)[0] == whole


def test_rejoined_letters_are_counted():
    assert repair_broken_words("ف ى الدعوى الت ي ذهب") == ("فى الدعوى التي ذهب", 2)


def test_the_conjunction_and_unknown_letters_are_left_alone():
    assert repair_broken_words("و لا يجوز ل رئيس") == ("و لا يجوز ل رئيس", 0)


def test_the_definite_article_joins_its_word():
    assert repair_broken_words("هذا ال فصل") == ("هذا الفصل", 1)


VOCABULARY = Counter({"أحكام": 40, "مادة": 120, "لرئيس": 5, "رئيس": 30, "جهات": 8})


@pytest.mark.parametrize(
    ("broken", "whole"),
    [
        ("أحكا م القانون", "أحكام القانون"),  # the stray letter ends the word before it
        ("رئي س مجلس", "رئيس مجلس"),
        ("من م ادة", "من مادة"),  # or starts the word after it
        ("مع ج هات", "مع جهات"),
        ("يجوز ل رئيس اللجنة", "يجوز لرئيس اللجنة"),
    ],
)
def test_an_ambiguous_letter_is_settled_by_the_words_of_the_document(broken, whole):
    assert repair_broken_words(broken, VOCABULARY) == (whole, 1)


def test_a_letter_the_document_cannot_explain_is_left_alone():
    # "ه" and "م" after a year stand for Hijri and Gregorian; nothing in the text settles them.
    assert repair_broken_words("1446 ه (", Counter({"القانون": 50})) == ("1446 ه (", 0)
    assert repair_broken_words("2025 م )", VOCABULARY) == ("2025 م )", 0)


def test_list_numbers_get_their_dash_back():
    assert clean_line("-١ العاملون") == "1- العاملون"
    assert clean_line("- 15 يوما") == "- 15 يوما"  # a dash bullet with a space is not a list number
