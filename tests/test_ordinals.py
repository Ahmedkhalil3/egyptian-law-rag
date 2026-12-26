import pytest

from egyptian_law_rag.ordinals import ordinal_to_int


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("الأولى", 1),
        ("الأول", 1),
        ("الثانية", 2),
        ("السابعة", 7),
        ("العاشرة", 10),
        ("الحادية عشرة", 11),
        ("الثالثة عشرة", 13),
        ("التاسعة عشرة", 19),
        ("العشرون", 20),
        ("الحادية والعشرون", 21),
        ("الثانية و العشرون", 22),
        ("الثلاثون", 30),
        ("الخامسة والأربعون", 45),
        ("الرابع والخمسون", 54),
        ("التسعون", 90),
        ("المئة", 100),
    ],
)
def test_ordinal_words_become_numbers(words, expected):
    assert ordinal_to_int(words) == expected


@pytest.mark.parametrize(
    "words",
    ["السابقة", "التالية", "ملغاة", "الحادية عشرة وأخرى", "ا"],
)
def test_words_that_are_not_numbers(words):
    assert ordinal_to_int(words) is None
