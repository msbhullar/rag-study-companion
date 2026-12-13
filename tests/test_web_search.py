import pytest

from rag import web_search as ws


class FakeTavilyClient:
    def __init__(self):
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return {"results": [
            {"title": "A", "url": "https://a.example", "content": "alpha", "score": 0.8},
            {"title": "", "url": "https://b.example", "content": "beta"},
            {"title": "no url", "url": "", "content": "skipped"},
        ]}


def test_tavily_maps_results():
    client = FakeTavilyClient()
    results = ws.TavilySearch(client=client).search("relu", k=3)
    assert client.calls == [("relu", {"max_results": 3, "search_depth": "basic"})]
    assert [r.url for r in results] == ["https://a.example", "https://b.example"]
    assert results[1].title == "https://b.example"  # falls back to the URL when there is no title


def test_web_results_to_docs_are_marked_web():
    docs = ws.web_results_to_docs([ws.WebResult("A", "https://a.example", "alpha", 0.8)], "tavily")
    assert docs[0].metadata["kind"] == "web" and docs[0].metadata["url"] == "https://a.example"


def test_get_web_search_is_optional(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert ws.get_web_search("tavily") is None  # no key -> no web search, app still works
    assert ws.get_web_search("none") is None
    with pytest.raises(ValueError):
        ws.get_web_search("altavista")
