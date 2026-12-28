from egyptian_law_rag.index import dataset_fingerprint, fill_store
from egyptian_law_rag.retrieval import Retriever, SearchResult
from egyptian_law_rag.vector_store import VectorStore

LEAVE = dict(
    id="labour-14-2025/annexed/47", article=47, text="لكل عامل حق في إجازة سنوية بأجر كامل"
)
HOURS = dict(id="labour-14-2025/annexed/80", article=80, text="ساعات العمل ثماني ساعات في اليوم")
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


def build_retriever(tmp_path, make_chunk, overlap_embedder, specs=(LEAVE, HOURS, SCHOOL)):
    store = VectorStore(tmp_path / "db", "test")
    chunks = [make_chunk(**spec) for spec in specs]
    fill_store(chunks, overlap_embedder, store)
    return Retriever(overlap_embedder, store, k=3)


def test_the_article_sharing_the_most_words_comes_first(tmp_path, make_chunk, overlap_embedder):
    retriever = build_retriever(tmp_path, make_chunk, overlap_embedder)
    results = retriever.search("إجازة سنوية")
    assert results[0].chunk.id == LEAVE["id"]
    assert [result.rank for result in results] == [1, 2, 3]
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_k_limits_how_many_articles_come_back(tmp_path, make_chunk, overlap_embedder):
    results = build_retriever(tmp_path, make_chunk, overlap_embedder).search("إجازة", k=1)
    assert [result.chunk.id for result in results] == [LEAVE["id"]]


def test_a_section_filter_hides_the_other_sections(tmp_path, make_chunk, overlap_embedder):
    # "حق" is in both the labour article and the constitution article.
    retriever = build_retriever(tmp_path, make_chunk, overlap_embedder)
    results = retriever.search("حق", section="constitution")
    assert [result.chunk.id for result in results] == [SCHOOL["id"]]


def test_an_empty_store_returns_nothing(tmp_path, overlap_embedder):
    retriever = Retriever(overlap_embedder, VectorStore(tmp_path / "db", "test"))
    assert retriever.search("أي شيء") == []


def test_the_index_is_rebuilt_only_when_the_dataset_changes(tmp_path, make_chunk, overlap_embedder):
    store = VectorStore(tmp_path / "db", "test")
    chunks = [make_chunk(**spec) for spec in (LEAVE, HOURS)]

    assert fill_store(chunks, overlap_embedder, store) == "rebuilt"
    calls = overlap_embedder.calls
    assert fill_store(chunks, overlap_embedder, store) == "up to date"
    assert overlap_embedder.calls == calls

    changed = [make_chunk(**LEAVE), make_chunk(**{**HOURS, "text": "نص آخر"})]
    assert dataset_fingerprint(changed) != dataset_fingerprint(chunks)
    assert fill_store(changed, overlap_embedder, store) == "rebuilt"

    assert fill_store(changed, overlap_embedder, store, rebuild=True) == "rebuilt"


def test_a_change_in_what_is_stored_with_an_article_reaches_the_index(
    tmp_path, make_chunk, overlap_embedder
):
    # The status of its law is stored with every article, and the model reads it. When the
    # status of the Constitution was corrected, the index still said "up to date", and would
    # have gone on showing the old one.
    store = VectorStore(tmp_path / "db", "test")
    chunks = [make_chunk(**LEAVE), make_chunk(**HOURS)]
    fill_store(chunks, overlap_embedder, store)
    corrected = [make_chunk(**LEAVE), make_chunk(**{**HOURS, "law_status": "repealed"})]

    assert dataset_fingerprint(corrected) != dataset_fingerprint(chunks)
    assert fill_store(corrected, overlap_embedder, store) == "rebuilt"
    found = Retriever(overlap_embedder, store).search(HOURS["text"])[0].chunk
    assert found.law_status == "repealed"


def test_the_store_always_answers_even_when_no_article_is_relevant(
    tmp_path, make_chunk, overlap_embedder
):
    # A vector store returns its nearest neighbours whatever the question is.
    # Deciding whether they are relevant is the answering step's job.
    retriever = build_retriever(tmp_path, make_chunk, overlap_embedder, specs=(LEAVE,))
    [result] = retriever.search("مراهنة")
    assert result.chunk.id == LEAVE["id"]
    assert result.score == 0.0


def test_after_a_rebuild_the_search_sees_the_new_articles(tmp_path, make_chunk, overlap_embedder):
    retriever = build_retriever(tmp_path, make_chunk, overlap_embedder, specs=(LEAVE,))
    bookmaker = make_chunk(
        **{**LEAVE, "id": "labour-14-2025/annexed/48", "article": 48, "text": "مراهنة"}
    )
    fill_store([bookmaker], overlap_embedder, retriever.store)
    assert [result.chunk.id for result in retriever.search("مراهنة")] == [bookmaker.id]


def test_each_result_carries_the_letter_the_model_will_know_it_by(make_chunk):
    results = [SearchResult(make_chunk(), score=0.9, rank=rank) for rank in (1, 2, 26)]

    assert [result.label for result in results] == ["A", "B", "Z"]
