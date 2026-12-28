import pytest
from conftest import CountingEmbedder

from egyptian_law_rag.config import MissingApiKeyError, Settings
from egyptian_law_rag.embeddings import CachedEmbedder, OpenAIEmbedder


def test_each_text_is_embedded_once_and_reused_afterwards(tmp_path, counting_embedder):
    embedder = CachedEmbedder(counting_embedder, tmp_path / "vectors.npz")
    first = embedder.embed_documents(["aaa", "bb", "aaa"])
    second = embedder.embed_documents(["bb", "ج"])
    assert counting_embedder.calls == [["aaa", "bb"], ["ج"]]
    assert first == [[3.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert second == [[2.0, 1.0], [1.0, 1.0]]


def test_the_cache_is_kept_between_runs(tmp_path, counting_embedder):
    path = tmp_path / "vectors.npz"
    CachedEmbedder(counting_embedder, path).embed_documents(["نص"])
    later = CountingEmbedder()
    assert CachedEmbedder(later, path).embed_query("نص") == [2.0, 1.0]
    assert later.calls == []


def test_the_cache_goes_by_its_model(tmp_path, counting_embedder):
    assert CachedEmbedder(counting_embedder, tmp_path / "vectors.npz").name == "counting"


def test_it_refuses_to_run_without_a_key():
    with pytest.raises(MissingApiKeyError, match="No OpenAI key"):
        OpenAIEmbedder(Settings(openai_api_key=""), client=object())


def test_the_name_is_safe_for_file_names_and_collections():
    settings = Settings(
        openai_api_key="k", embedding_model="text-embedding-3-large", embedding_dimensions=1024
    )
    assert OpenAIEmbedder(settings, client=object()).name == "openai-text-embedding-3-large-1024d"


def test_requests_go_out_in_batches_and_the_vectors_keep_their_order(fake_openai):
    embedder = OpenAIEmbedder(Settings(openai_api_key="k"), client=fake_openai, batch_size=100)
    texts = ["x" * (index % 7 + 1) for index in range(250)]
    vectors = embedder.embed_documents(texts)
    assert [len(request[0]) for request in fake_openai.requests] == [100, 100, 50]
    assert [vector[0] for vector in vectors] == [float(len(text)) for text in texts]
    assert embedder.calls == 3
    assert embedder.tokens_used == sum(len(text) for text in texts)
    assert fake_openai.requests[0][2] == {}


def test_dimensions_are_sent_only_when_asked_for(fake_openai):
    settings = Settings(openai_api_key="k", embedding_dimensions=256)
    OpenAIEmbedder(settings, client=fake_openai).embed_query("hi")
    assert fake_openai.requests[0][2] == {"dimensions": 256}
