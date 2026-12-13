# rag/web_search.py
# Optional web search used by corrective RAG when the student's notes do not cover a question.
#
# Providers share one tiny interface:
#   provider.name                    short label shown with the sources ("tavily", ...)
#   provider.search(query, k)     -> list[WebResult], best first
#
# Choose a provider with WEB_SEARCH_PROVIDER in .env (default "tavily"). The app works
# without any search key: get_web_search() returns None and corrective RAG abstains
# instead of searching. To add another provider, write a class with the same two
# members and register it in PROVIDERS.

import os
from dataclasses import asdict, dataclass

from langchain_core.documents import Document


@dataclass
class WebResult:
    title: str
    url: str
    content: str
    score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class TavilySearch:
    """Tavily search API (https://tavily.com). Needs TAVILY_API_KEY."""

    name = "tavily"

    def __init__(self, api_key: str | None = None, client=None, search_depth: str = "basic"):
        if client is None:
            from tavily import TavilyClient

            client = TavilyClient(api_key or os.environ["TAVILY_API_KEY"])
        self.client = client
        self.search_depth = search_depth

    @staticmethod
    def available() -> bool:
        return bool(os.getenv("TAVILY_API_KEY"))

    def search(self, query: str, k: int = 4) -> list[WebResult]:
        response = self.client.search(query, max_results=k, search_depth=self.search_depth)
        results = []
        for r in response.get("results", [])[:k]:
            if not r.get("url") or not r.get("content"):
                continue
            results.append(WebResult(title=r.get("title") or r["url"], url=r["url"],
                                     content=r["content"], score=r.get("score")))
        return results


class StaticWebSearch:
    """Returns fixed results. Used by tests and for offline demos."""

    name = "static"

    def __init__(self, results: list[WebResult] | None = None):
        self.results = results or []
        self.queries: list[str] = []

    @staticmethod
    def available() -> bool:
        return True

    def search(self, query: str, k: int = 4) -> list[WebResult]:
        self.queries.append(query)
        return self.results[:k]


PROVIDERS = {"tavily": TavilySearch}


def get_web_search(name: str | None = None):
    """Return the configured provider, or None when web search is off or has no key."""
    name = (name or os.getenv("WEB_SEARCH_PROVIDER", "tavily")).strip().lower()
    if name in ("", "none", "off", "false", "0"):
        return None
    cls = PROVIDERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown WEB_SEARCH_PROVIDER {name!r}; choose from {sorted(PROVIDERS)} or 'none'")
    return cls() if cls.available() else None


def web_results_to_docs(results: list[WebResult], provider: str = "web") -> list[Document]:
    return [
        Document(
            page_content=r.content,
            metadata={"kind": "web", "source": r.title, "title": r.title, "url": r.url,
                      "score": r.score, "provider": provider},
        )
        for r in results
    ]
