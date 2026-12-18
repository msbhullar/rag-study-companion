# rag/retrieval.py
# Retrieval strategies:
#   basic            top-k chunks by cosine similarity
#   sentence_window  top-k chunks, each expanded with its neighbouring chunks
#                    (chunk_index - window .. chunk_index + window) from the same source
#   auto_merging     top-k chunks; chunks from the same page are merged into one passage
#   auto             keyword query router picks sentence_window or auto_merging
#
# Every returned Document carries metadata used for citations and evaluation:
#   source, pages (list[int]), page (first page), chunk_ids (list[str]), strategy, score

from langchain_core.documents import Document

from rag.chunking import make_chunk_id

STRATEGIES = ("basic", "sentence_window", "auto_merging", "auto")

FACTUAL_KEYWORDS = ["what is", "define", "explain", "how does", "what are"]
BROAD_KEYWORDS = ["summarize", "summarise", "overview", "list all", "what topics", "everything about"]


def query_router(query: str) -> str:
    """Keyword router: broad/summary questions -> auto_merging, everything else -> sentence_window."""
    q = query.lower()
    if any(kw in q for kw in BROAD_KEYWORDS):
        return "auto_merging"
    return "sentence_window"


def _join_texts(texts: list[str], max_overlap: int = 200) -> str:
    """Concatenate consecutive chunks, removing the text they share because of chunk_overlap."""
    out = ""
    for t in texts:
        if not out:
            out = t
            continue
        overlap = 0
        for n in range(min(max_overlap, len(out), len(t)), 0, -1):
            if out.endswith(t[:n]):
                overlap = n
                break
        sep = "" if overlap else "\n"
        out = out + sep + t[overlap:]
    return out


def _passage(chunks: list[Document], strategy: str, score: float | None) -> Document:
    chunks = sorted(chunks, key=lambda c: c.metadata["chunk_index"])
    pages = sorted({int(c.metadata["page"]) for c in chunks})
    return Document(
        page_content=_join_texts([c.page_content for c in chunks]),
        metadata={
            "source": chunks[0].metadata["source"],
            "page": pages[0],
            "pages": pages,
            "chunk_ids": [c.metadata["chunk_id"] for c in chunks],
            "strategy": strategy,
            "score": score,
            # imported course material (rag/course_sources.py) links back to Drive / Canvas / Notion
            **{k: chunks[0].metadata[k] for k in ("url", "origin") if chunks[0].metadata.get(k)},
        },
    )


def basic_retrieve(store, query: str, k: int = 4) -> list[Document]:
    return [_passage([d], "basic", d.metadata.get("score")) for d in store.search(query, k=k)]


def sentence_window_retrieve(store, query: str, k: int = 4, window: int = 1) -> list[Document]:
    """Expand every hit with `window` chunks on each side, merging windows that overlap."""
    hits = store.search(query, k=k)
    # One [lo, hi] interval of chunk indexes per hit.
    intervals = []
    for rank, hit in enumerate(hits):
        idx = int(hit.metadata["chunk_index"])
        intervals.append(
            {"source": hit.metadata["source"], "lo": max(0, idx - window), "hi": idx + window,
             "rank": rank, "score": hit.metadata.get("score")}
        )

    # Merge overlapping or touching intervals from the same source, so neighbouring
    # hits do not put the same chunk into the context twice. A merged interval keeps
    # the rank and score of its best hit.
    merged: list[dict] = []
    for iv in sorted(intervals, key=lambda x: (x["source"], x["lo"])):
        last = merged[-1] if merged else None
        if last and last["source"] == iv["source"] and iv["lo"] <= last["hi"] + 1:
            last["hi"] = max(last["hi"], iv["hi"])
            if iv["rank"] < last["rank"]:
                last["rank"], last["score"] = iv["rank"], iv["score"]
        else:
            merged.append(dict(iv))
    merged.sort(key=lambda x: x["rank"])

    passages = []
    for iv in merged:
        ids = [make_chunk_id(iv["source"], i) for i in range(iv["lo"], iv["hi"] + 1)]
        chunks = store.get_by_ids(ids)
        if chunks:
            passages.append(_passage(chunks, "sentence_window", iv["score"]))
    return passages


def auto_merging_retrieve(store, query: str, k: int = 6, merge_threshold: int = 2) -> list[Document]:
    """Group hits by (source, page); pages with >= merge_threshold hits become one passage."""
    hits = store.search(query, k=k)
    groups: dict[tuple, list[Document]] = {}
    for hit in hits:
        groups.setdefault((hit.metadata["source"], hit.metadata["page"]), []).append(hit)

    passages = []
    for chunks in groups.values():  # dicts keep insertion order = rank of the best hit
        best = chunks[0].metadata.get("score")
        if len(chunks) >= merge_threshold:
            passages.append(_passage(chunks, "auto_merging", best))
        else:
            passages.extend(_passage([c], "auto_merging", c.metadata.get("score")) for c in chunks)
    return passages


def retrieve(store, query: str, strategy: str = "auto", k: int | None = None) -> list[Document]:
    if strategy == "auto":
        strategy = query_router(query)
    if strategy == "basic":
        return basic_retrieve(store, query, k=k or 4)
    if strategy == "sentence_window":
        return sentence_window_retrieve(store, query, k=k or 4)
    if strategy == "auto_merging":
        return auto_merging_retrieve(store, query, k=k or 6)
    raise ValueError(f"Unknown strategy {strategy!r}; choose from {STRATEGIES}")
