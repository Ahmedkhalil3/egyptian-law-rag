"""The registry of laws: it must be sound, and say of each law what is true."""

from egyptian_law_rag.registry import load_registry


def test_the_real_registry_is_sound():
    assert load_registry().check() == []


def test_the_constitution_is_amended_not_superseded():
    # The first measurement showed the model refusing every question about the Constitution.
    # Its text was marked "superseded", and the model is told that a superseded law is not
    # the current law. The Constitution is in force; only this text is older than the
    # amendments of 2019.
    constitution = next(law for law in load_registry().laws if law.id == "constitution-2014")

    assert constitution.status == "amended"
    assert "2019 amendments" in constitution.note
