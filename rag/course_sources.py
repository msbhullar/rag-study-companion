# rag/course_sources.py
# Pull course material into the knowledge base from where students keep it, through MCP servers:
#
#   drive    Google Drive    lecture slides (Google Slides, .pptx, PDF), Google Docs notes
#   canvas   Canvas LMS      course files: slide decks, handouts, readings
#   notion   Notion          study-notes pages
#
# Every source has the same two steps:
#   search(query, ...)   -> list[Item]                what could be imported (nothing is stored yet)
#   fetch(item_id, ...)  -> Material                  the text of one item, split into sections
# and import_items() chunks, embeds and stores the chosen items like an uploaded PDF. A person picks what
# to import from the search results, so nothing lands in the knowledge base unseen.
#
# Imported chunks keep their origin: source "<provider>: <title>", plus "origin" and "url" metadata,
# so a citation can link back to the slide deck in Drive or the file in Canvas.

import os
from dataclasses import asdict, dataclass, field
from urllib.parse import urlparse

from rag.chunking import chunk_sections, pdf_pages, pptx_slides

MAX_DOWNLOAD_MB = float(os.getenv("MAX_IMPORT_MB", "50"))

PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
PDF = "application/pdf"


@dataclass
class Item:
    id: str
    title: str
    provider: str
    kind: str = ""          # mime type or "course" / "page"
    url: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Material:
    title: str
    provider: str
    sections: list[tuple[int, str]]  # (slide / page / section number, text)
    url: str | None = None

    @property
    def source(self) -> str:
        return f"{self.provider}: {self.title}"


def _sections_from_bytes(data: bytes, name: str, mime: str | None) -> list[tuple[int, str]]:
    name, mime = name.lower(), (mime or "").lower()
    if mime == PDF or name.endswith(".pdf"):
        return pdf_pages(data)
    if mime == PPTX or name.endswith(".pptx"):
        return pptx_slides(data)
    if mime.startswith("text/") or name.endswith((".txt", ".md", ".markdown")):
        return [(1, data.decode("utf-8", errors="replace"))]
    raise ValueError(f"Can't read {name or 'this file'} ({mime or 'unknown type'}): import PDF, PPTX or text files")


class DriveSource:
    """Google Drive through Google's Drive MCP server (search_files, read_file_content)."""

    provider = "drive"
    server = "google_drive"
    FOLDER = "application/vnd.google-apps.folder"

    def __init__(self, hub):
        self.hub = hub

    @staticmethod
    def drive_query(query: str) -> str:
        """Plain words -> Drive's query syntax. A query that already uses the syntax passes through."""
        q = query.strip()
        if not q:
            return f"mimeType != '{DriveSource.FOLDER}'"
        if any(op in q for op in (" contains ", " = ", " != ", " in ")):
            return q
        q = q.replace("\\", "\\\\").replace("'", "\\'")
        return f"(title contains '{q}' or fullText contains '{q}') and mimeType != '{DriveSource.FOLDER}'"

    def search(self, query: str = "", limit: int = 20, **_) -> list[Item]:
        raw = self.hub.call(self.server, "search_files", {"query": self.drive_query(query), "pageSize": limit})
        files = raw.get("files", []) if isinstance(raw, dict) else []
        return [Item(id=f["id"], title=f.get("title") or f.get("name") or f["id"], provider=self.provider,
                     kind=f.get("mimeType", ""), url=f.get("viewUrl") or f.get("webViewLink"))
                for f in files if f.get("mimeType") != self.FOLDER][:limit]

    def fetch(self, item_id: str, title: str | None = None, **_) -> Material:
        raw = self.hub.call(self.server, "read_file_content", {"fileId": item_id})
        if not isinstance(raw, dict):
            raw = {"fileContent": str(raw)}
        text = raw.get("fileContent") or ""
        if not text.strip():
            raise ValueError(f"Drive returned no text for {title or item_id}")
        return Material(title=raw.get("title") or title or item_id, provider=self.provider,
                        sections=_split_slides(text), url=raw.get("viewUrl"))


def _split_slides(text: str) -> list[tuple[int, str]]:
    """Drive exports a deck as one text; keep slide/page breaks (form feeds) as sections when there are any."""
    parts = [p for p in text.split("\f")]
    return [(i, p) for i, p in enumerate(parts, start=1) if p.strip()] or [(1, text)]


class CanvasSource:
    """Canvas LMS through a Canvas MCP server (canvas_list_courses, canvas_list_files, canvas_get_file).

    The MCP server finds the file and returns its signed download URL; the bytes are then downloaded
    (MCP tool results are text, not 50 MB slide decks). The Canvas token is only sent to CANVAS_DOMAIN."""

    provider = "canvas"
    server = "canvas"

    def __init__(self, hub, http=None):
        self.hub = hub
        self.http = http

    def courses(self) -> list[Item]:
        raw = self.hub.call(self.server, "canvas_list_courses", {})
        return [Item(id=str(c["id"]), title=c.get("name") or c.get("course_code") or str(c["id"]),
                     provider=self.provider, kind="course", extra={"course_code": c.get("course_code")})
                for c in (raw if isinstance(raw, list) else [])]

    def search(self, query: str = "", limit: int = 50, course_id: str | int | None = None, **_) -> list[Item]:
        """Without a course: the student's courses. With one: that course's files whose name matches."""
        if course_id in (None, ""):
            courses = self.courses()
            return [c for c in courses if query.lower() in c.title.lower()][:limit] if query else courses[:limit]
        raw = self.hub.call(self.server, "canvas_list_files", {"course_id": int(course_id)})
        files = raw if isinstance(raw, list) else []
        q = query.lower().strip()
        items = [Item(id=str(f["id"]), title=f.get("display_name") or f.get("filename") or str(f["id"]),
                      provider=self.provider, kind=f.get("content-type", ""),
                      extra={"course_id": str(course_id), "size": f.get("size")})
                 for f in files if not q or q in (f.get("display_name") or "").lower()]
        return items[:limit]

    def _download(self, url: str) -> bytes:
        import httpx

        headers = {}
        domain = os.getenv("CANVAS_DOMAIN", "").strip().removeprefix("https://").strip("/")
        if domain and urlparse(url).hostname == domain and os.getenv("CANVAS_API_TOKEN"):
            headers["Authorization"] = "Bearer " + os.environ["CANVAS_API_TOKEN"]
        client = self.http or httpx.Client(follow_redirects=True, timeout=120)
        with client.stream("GET", url, headers=headers) as r:
            r.raise_for_status()
            data = b""
            for chunk in r.iter_bytes():
                data += chunk
                if len(data) > MAX_DOWNLOAD_MB * 1024 * 1024:
                    raise ValueError(f"File is larger than {MAX_DOWNLOAD_MB:.0f} MB (MAX_IMPORT_MB)")
        return data

    def fetch(self, item_id: str, title: str | None = None, **_) -> Material:
        f = self.hub.call(self.server, "canvas_get_file", {"file_id": int(item_id)})
        if not isinstance(f, dict) or not f.get("url"):
            raise ValueError(f"Canvas gave no download link for file {item_id}")
        name = f.get("display_name") or f.get("filename") or title or item_id
        sections = _sections_from_bytes(self._download(f["url"]), name, f.get("content-type"))
        domain = os.getenv("CANVAS_DOMAIN", "").strip().removeprefix("https://").strip("/")
        link = f"https://{domain}/files/{item_id}" if domain else None
        return Material(title=name, provider=self.provider, sections=sections, url=link)


class NotionSource:
    """Notion through either Notion's hosted MCP server (notion-search, notion-fetch) or the local
    @notionhq/notion-mcp-server (API-post-search, API-retrieve-page-markdown). It checks which tools exist."""

    provider = "notion"
    server = "notion"

    def __init__(self, hub):
        self.hub = hub

    def _remote(self) -> bool:
        return "notion-search" in self.hub.tool_names(self.server)

    def search(self, query: str = "", limit: int = 20, **_) -> list[Item]:
        if self._remote():
            raw = self.hub.call(self.server, "notion-search", {"query": query or "notes"})
            rows = raw.get("results", []) if isinstance(raw, dict) else raw if isinstance(raw, list) else []
            return [Item(id=r.get("id") or r.get("url"), title=r.get("title") or "Untitled", provider=self.provider,
                         kind="page", url=r.get("url")) for r in rows if isinstance(r, dict)][:limit]
        raw = self.hub.call(self.server, "API-post-search", {
            "query": query, "filter": {"property": "object", "value": "page"}, "page_size": min(limit, 100)})
        rows = raw.get("results", []) if isinstance(raw, dict) else []
        return [Item(id=r["id"], title=_notion_title(r), provider=self.provider, kind="page", url=r.get("url"))
                for r in rows][:limit]

    def fetch(self, item_id: str, title: str | None = None, **_) -> Material:
        if self._remote():
            raw = self.hub.call(self.server, "notion-fetch", {"id": item_id})
            if isinstance(raw, dict):
                text = raw.get("text") or raw.get("markdown") or raw.get("content") or ""
                return Material(title=raw.get("title") or title or item_id, provider=self.provider,
                                sections=[(1, text)], url=raw.get("url"))
            return Material(title=title or item_id, provider=self.provider, sections=[(1, str(raw))])
        raw = self.hub.call(self.server, "API-retrieve-page-markdown", {"page_id": item_id})
        text = raw.get("markdown", "") if isinstance(raw, dict) else str(raw)
        if not title:
            page = self.hub.call(self.server, "API-retrieve-a-page", {"page_id": item_id})
            title = _notion_title(page) if isinstance(page, dict) else None
        return Material(title=title or item_id, provider=self.provider, sections=[(1, text)],
                        url=f"https://www.notion.so/{item_id.replace('-', '')}")


def _notion_title(page: dict) -> str:
    for prop in (page.get("properties") or {}).values():
        if isinstance(prop, dict) and prop.get("type") == "title":
            return "".join(t.get("plain_text", "") for t in prop.get("title", [])) or "Untitled"
    return "Untitled"


SOURCES = {"drive": DriveSource, "canvas": CanvasSource, "notion": NotionSource}


def get_source(provider: str, hub=None):
    from rag.mcp_hub import get_hub

    cls = SOURCES.get(provider)
    if cls is None:
        raise ValueError(f"Unknown source {provider!r}; choose from {sorted(SOURCES)}")
    return cls(hub or get_hub())


def material_chunks(m: Material):
    extra = {"origin": m.provider}
    if m.url:
        extra["url"] = m.url
    return chunk_sections(m.sections, m.source, extra)


def import_items(provider: str, items: list[str | dict], store=None, hub=None) -> list[dict]:
    """Fetch, chunk, embed and store each chosen item. Re-importing an item replaces its old chunks.
    `items` are ids, or {"id", "title"?} dicts from search(). One failure doesn't stop the rest."""
    source = get_source(provider, hub)
    if store is None:
        from rag.store import PgChunkStore

        store = PgChunkStore()
    report = []
    for it in items:
        item_id, title = (it, None) if isinstance(it, str) else (str(it["id"]), it.get("title"))
        try:
            material = source.fetch(item_id, title=title)
            chunks = material_chunks(material)
            if not chunks:
                raise ValueError("no text found (scanned slides need OCR first)")
            store.replace_source(material.source, chunks)
            report.append({"id": item_id, "source": material.source, "chunks": len(chunks), "ok": True})
        except Exception as exc:
            report.append({"id": item_id, "title": title, "ok": False, "error": str(exc)})
    return report


def main():
    import argparse
    import json

    p = argparse.ArgumentParser(description="Import course material through MCP servers")
    p.add_argument("provider", choices=sorted(SOURCES))
    p.add_argument("action", choices=["search", "import"])
    p.add_argument("terms", nargs="*", help="search words, or ids to import")
    p.add_argument("--course", help="Canvas course id (search lists courses without it)")
    args = p.parse_args()
    if args.action == "search":
        for item in get_source(args.provider).search(" ".join(args.terms), course_id=args.course):
            print(f"{item.id}\t{item.kind}\t{item.title}")
    else:
        print(json.dumps(import_items(args.provider, args.terms), indent=2))


if __name__ == "__main__":
    main()
