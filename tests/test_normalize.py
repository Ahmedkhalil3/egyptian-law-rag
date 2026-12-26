import pytest

from egyptian_law_rag.normalize import normalize


def test_light_unifies_digits_and_removes_invisible_characters():
    # U+200F right-to-left mark, U+00A0 no-break space, U+200B zero-width space
    assert normalize("المادة\u200f ١٢\u00a0من\u200b القانون") == "المادة 12 من القانون"


def test_light_removes_diacritics_and_tatweel():
    assert normalize("يَعْمَل بِأَحْكَام هذا القـانون") == "يعمل بأحكام هذا القانون"


def test_light_turns_ligatures_into_plain_letters():
    assert normalize("ﻻ يجوز") == "لا يجوز"


def test_light_collapses_whitespace():
    assert normalize("المادة\n\n ١٢\t  من   القانون ") == "المادة 12 من القانون"


def test_light_keeps_spelling_variants_apart():
    assert normalize("أن") != normalize("ان")
    assert normalize("مادة") != normalize("ماده")


def test_match_folds_spelling_variants():
    assert normalize("مادّة أنشئت", "match") == normalize("مادة انشيت", "match")
    assert normalize("يجرى", "match") == normalize("يجري", "match")


def test_unknown_level_is_rejected():
    with pytest.raises(ValueError):
        normalize("نص", "heavy")


def test_private_use_glyphs_become_spaces():
    # Some PDFs encode a space as a glyph in a private-use area, such as U+E823.
    assert normalize("مطلوب\ue823ا") == "مطلوب ا"
