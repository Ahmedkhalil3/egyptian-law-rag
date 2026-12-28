from egyptian_law_rag.chunks import Chunk, load_chunks
from egyptian_law_rag.config import DATASET_FILE


def test_a_citation_names_the_law_its_year_and_the_article(make_chunk):
    chunk = make_chunk()
    assert chunk.citation_ar == "قانون العمل رقم 14 لسنة 2025، المادة 113"
    assert chunk.citation_en == "Labour Law No. 14 of 2025, Article 113"


def test_articles_of_the_issuing_law_say_so(make_chunk):
    chunk = make_chunk(part="issuance", article=3)
    assert chunk.citation_ar == "قانون العمل رقم 14 لسنة 2025، المادة 3 (قانون الإصدار)"
    assert chunk.citation_en == "Labour Law No. 14 of 2025, Article 3 (issuing law)"


def test_the_constitution_has_no_law_number(make_chunk):
    chunk = make_chunk(
        law_number=None,
        law_title_ar="دستور جمهورية مصر العربية",
        law_title_en="Constitution of Egypt (2014 text)",
        part="main",
        article=15,
    )
    assert chunk.citation_ar == "دستور جمهورية مصر العربية، المادة 15"
    assert chunk.citation_en == "Constitution of Egypt (2014 text), Article 15"


def test_the_embedded_text_starts_with_where_the_article_sits(make_chunk):
    assert make_chunk().to_embed_text().split("\n") == [
        "قانون العمل رقم 14 لسنة 2025، المادة 113",
        "الكتاب الثالث: علاقات العمل > الباب الأول: علاقات العمل الفردية",
        "لا يجوز لصاحب العمل أن يقتطع من أجر العامل أكثر من عشرة بالمائة.",
    ]
    # Without a chapter heading there are only two lines.
    assert make_chunk(chapter="").to_embed_text().count("\n") == 1


def test_metadata_holds_only_single_values(make_chunk):
    for value in make_chunk().to_metadata().values():
        assert isinstance(value, (str, int))
    assert make_chunk(law_number=None).to_metadata()["law_number"] == 0


def test_a_chunk_survives_a_round_trip_through_the_store(make_chunk):
    for chunk in (make_chunk(), make_chunk(law_number=None)):
        assert Chunk.from_metadata(chunk.to_metadata(), chunk.text) == chunk


def test_the_real_dataset_loads():
    chunks = load_chunks(DATASET_FILE)
    assert len(chunks) > 900
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(chunk.text for chunk in chunks)
