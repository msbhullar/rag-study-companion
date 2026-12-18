# rag/web_search.py
# Optional web search used by corrective RAG when the student's notes do not cover a question.
#
# Providers share one tiny interface:
#   provider.name                    short label shown with the sources ("tavily", ...)
#   provider.search(query, k)     -> list[WebResult], best first
#
# Choose a provider with WEB_SEARCH_PROVIDER in .env (default "tavily"; "mcp" calls a search tool on an
# MCP server instead, see rag/mcp_hub.py). The app works
# without any search key: get_web_search() returns None and corrective RAG abstains
# instead of searching. To add another provider, write a class with the same two
# members and register it in PROVIDERS.

import os
import re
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


class MCPWebSearch:
    """Web search through a tool on an MCP server (default: Tavily's tavily_search on the "web_search" server
    in mcp_servers.json). Any search server works if its results parse: JSON with a results/web list, or
    Title:/URL:/Content: text blocks (Tavily's format). Change MCP_WEB_SEARCH_TOOL for another server."""

    name = "mcp"

    def __init__(self, hub=None, server: str | None = None, tool: str | None = None):
        from rag.mcp_hub import get_hub

        self.hub = hub or get_hub()
        self.server = server or os.getenv("MCP_WEB_SEARCH_SERVER", "web_search")
        self.tool = tool or os.getenv("MCP_WEB_SEARCH_TOOL", "tavily_search")
        self.name = f"mcp:{self.server}"

    @staticmethod
    def available(hub=None) -> bool:
        from rag.mcp_hub import get_hub

        return (hub or get_hub()).available(os.getenv("MCP_WEB_SEARCH_SERVER", "web_search"))

    def search(self, query: str, k: int = 4) -> list[WebResult]:
        raw = self.hub.call(self.server, self.tool, {"query": query, "max_results": k})
        return parse_search_results(raw)[:k]


_FIELD = re.compile(r"^(Title|URL|Content|Score):\s?(.*)$")


def parse_search_results(raw) -> list[WebResult]:
    """Search results from an MCP tool, in whichever of the common shapes they come."""
    if isinstance(raw, dict):
        for key in ("results", "web", "items", "organic"):
            if key in raw:
                inner = raw[key]
                return parse_search_results(inner.get("results", inner) if isinstance(inner, dict) else inner)
        return []
    if isinstance(raw, list):
        out = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            url = r.get("url") or r.get("link")
            content = r.get("content") or r.get("snippet") or r.get("description") or r.get("text")
            if url and content:
                out.append(WebResult(title=r.get("title") or url, url=url, content=content, score=r.get("score")))
        return out
    out, cur, last = [], {}, None
    for line in str(raw).splitlines():
        m = _FIELD.match(line.strip())
        if m:
            key, value = m.group(1).lower(), m.group(2)
            if key == "title" and cur:
                out.append(cur)
                cur = {}
            cur[key], last = value, key
        elif last == "content" and line.strip() and not line.startswith(("Images:", "Raw Content:", "Favicon:")):
            cur["content"] += "\n" + line.strip()
        else:
            last = None
    if cur:
        out.append(cur)
    results = []
    for r in out:
        if r.get("url") and r.get("content"):
            try:
                score = float(r["score"]) if r.get("score") else None
            except ValueError:
                score = None
            results.append(WebResult(title=r.get("title") or r["url"], url=r["url"], content=r["content"].strip(),
                                     score=score))
    return results


PROVIDERS = {"tavily": TavilySearch, "mcp": MCPWebSearch}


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
