import pytest
from app.retriever import CatalogRetriever


@pytest.fixture
def retriever():
    return CatalogRetriever()


def test_retriever_loads_catalog(retriever):
    assert len(retriever.catalog) > 0
    assert len(retriever.url_allowlist) > 0


def test_semantic_search_returns_results(retriever):
    results = retriever.retrieve("cognitive ability test for developers")
    assert len(results) > 0


def test_semantic_search_with_filters(retriever):
    results = retriever.retrieve("personality test", filters={"test_types": ["P"]})
    for item in results:
        assert item.get("test_type") == "P"


def test_retrieve_by_name(retriever):
    results = retriever.retrieve_by_names(["OPQ32"])
    assert len(results) > 0
    assert "OPQ" in results[0]["name"]


def test_retrieve_by_name_fuzzy(retriever):
    results = retriever.retrieve_by_names(["OPQ"])
    assert len(results) > 0


def test_is_valid_url(retriever):
    valid_url = list(retriever.url_allowlist)[0]
    assert retriever.is_valid_url(valid_url) == True
    assert retriever.is_valid_url("https://invalid.com/test") == False


def test_find_url_by_name(retriever):
    url = retriever.find_url_by_name("OPQ32")
    assert url is not None
    assert url.startswith("https://www.shl.com/")


def test_top_k_limit(retriever):
    results = retriever.retrieve("test", top_k=5)
    assert len(results) <= 5
