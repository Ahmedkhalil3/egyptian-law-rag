from egyptian_law_rag.index import dataset_fingerprint, fill_store
from egyptian_law_rag.keywords import KeywordIndex
from egyptian_law_rag.normalize import normalize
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


def test_the_store_hands_out_what_it_holds_and_how_close_it_is_to_a_vector(tmp_path, make_chunk):
    store = VectorStore(tmp_path / "db", "test")
    first, second = make_chunk(), make_chunk(id="labour-14-2025/annexed/80", article=80)
    store.add([first, second], [[1.0, 0.0], [0.0, 2.0]])

    assert sorted(chunk.id for chunk in store.chunks()) == [first.id, second.id]
    same = store.lookup([1.0, 0.0], [first.id])
    assert [(chunk.id, round(score, 6)) for chunk, score in same] == [(first.id, 1.0)]
    # The length of the stored vector does not matter, only where it points.
    assert round(store.lookup([0.0, 1.0], [second.id])[0][1], 6) == 1.0
    assert round(store.lookup([1.0, 0.0], [second.id])[0][1], 6) == 0.0


def test_looking_up_what_the_store_does_not_hold_returns_what_it_does(tmp_path, make_chunk):
    store = VectorStore(tmp_path / "db", "test")
    only = make_chunk()
    store.add([only], [[1.0, 0.0]])

    found = store.lookup([1.0, 0.0], [only.id, "nowhere/main/1"])

    assert [chunk.id for chunk, _ in found] == [only.id]
    assert store.lookup([1.0, 0.0], []) == []


class TwoSubjectsEmbedder:
    """Stands for an embedding model that tells two subjects apart: compensation, and a law."""

    name = "two-subjects"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        folded = normalize(text, "match")
        return [float("التعويض" in folded), float("يلغي" in folded), float("يحسب" in folded)]


def the_three_articles(make_chunk) -> list:
    compensation = make_chunk(
        id="labour-14-2025/annexed/165",
        article=165,
        text="التعويض عن الفصل يكون أجر شهرين عن كل سنة من الخدمة",
    )
    other = make_chunk(
        id="labour-14-2025/annexed/166", article=166, text="التعويض يحسب على أساس آخر أجر للعامل"
    )
    repeal = make_chunk(
        id="labour-14-2025/issuance/12",
        part="issuance",
        article=12,
        text="يلغى القانون رقم 12 لسنة 2003 بإصدار قانون العمل",
    )
    return [compensation, other, repeal]


def a_filled_store(tmp_path, make_chunk) -> VectorStore:
    store = VectorStore(tmp_path / "db", "test")
    fill_store(the_three_articles(make_chunk), TwoSubjectsEmbedder(), store)
    return store


ABOUT_BOTH = "ما التعويض عن الفصل، وهل قانون رقم 12 لسنة 2003 لا يزال ساريا؟"


def test_the_last_place_goes_to_the_best_article_by_words(tmp_path, make_chunk):
    # A short article that repeals a law shares little meaning with a question about
    # compensation, so the search by meaning misses it. The question names its number.
    store = a_filled_store(tmp_path, make_chunk)
    compensation, other, repeal = the_three_articles(make_chunk)

    by_meaning = Retriever(TwoSubjectsEmbedder(), store, k=2).search(ABOUT_BOTH)
    both = Retriever(TwoSubjectsEmbedder(), store, k=2, keywords=KeywordIndex(store.chunks()))
    results = both.search(ABOUT_BOTH)

    assert [result.chunk.id for result in by_meaning] == [compensation.id, other.id]
    assert [result.chunk.id for result in results] == [compensation.id, repeal.id]
    assert [result.rank for result in results] == [1, 2]
    assert [result.label for result in results] == ["A", "B"]
    # The article brought in by the words carries a similarity like every other result:
    # a low one, because by meaning it is far from the question.
    assert results[1].score < results[0].score


def test_the_place_by_words_is_not_given_twice(tmp_path, make_chunk):
    store = a_filled_store(tmp_path, make_chunk)
    keywords = KeywordIndex(store.chunks())

    # Here the best article by words is also the best by meaning: the list stays as it was.
    for k in (2, 3):
        plain = Retriever(TwoSubjectsEmbedder(), store, k=k).search("التعويض")
        both = Retriever(TwoSubjectsEmbedder(), store, k=k, keywords=keywords).search("التعويض")
        assert [result.chunk.id for result in both] == [result.chunk.id for result in plain]


def test_a_single_result_comes_from_meaning_alone(tmp_path, make_chunk):
    one = Retriever(TwoSubjectsEmbedder(), a_filled_store(tmp_path, make_chunk), k=1)
    one.keywords = KeywordIndex(one.store.chunks())

    assert [result.chunk.id for result in one.search(ABOUT_BOTH)] == ["labour-14-2025/annexed/165"]
