# rag/store.py
# Two interchangeable chunk stores with the same small interface:
#   search(query, k)   -> top-k chunks, best first, each with metadata["score"]
#   get_by_ids(ids)    -> chunks by id (used to fetch neighbouring chunks)
#
#   all_chunks()       -> every chunk (builds the BM25 index for hybrid search)
#   cosine_scores(q, docs) -> cosine similarity of q to each doc
#
# PgChunkStore is the production store (pgvector via langchain-postgres).
# MemoryChunkStore keeps vectors in NumPy; the evaluation harness and tests use
# it so they can run without a database.

import hashlib
import re

import numpy as np
from langchain_core.documents import Document

from rag.config import COLLECTION_NAME, database_url, get_embeddings


def _fingerprint(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text).strip().lower().encode()).hexdigest()


def dedupe(docs: list[Document]) -> list[Document]:
    """Drop chunks whose id or normalised text was already seen (keeps rank order)."""
    seen_ids, seen_text, out = set(), set(), []
    for doc in docs:
        cid = doc.metadata.get("chunk_id") or doc.id
        fp = _fingerprint(doc.page_content)
        if (cid and cid in seen_ids) or fp in seen_text:
            continue
        if cid:
            seen_ids.add(cid)
        seen_text.add(fp)
        out.append(doc)
    return out


class PgChunkStore:
    def __init__(self, collection_name: str = COLLECTION_NAME, embeddings=None):
        from langchain_postgres import PGVector

        self.collection_name = collection_name
        self.vectorstore = PGVector(
            embeddings=embeddings or get_embeddings(),
            connection=database_url(),
            collection_name=collection_name,
            use_jsonb=True,
        )

    def search(self, query: str, k: int = 4) -> list[Document]:
        # Over-fetch a little so de-duplication still leaves k results.
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k * 2)
        docs = []
        for doc, score in results:
            doc.metadata["score"] = float(score)
            docs.append(doc)
        return dedupe(docs)[:k]

    def get_by_ids(self, ids: list[str]) -> list[Document]:
        if not ids:
            return []
        return self.vectorstore.get_by_ids(ids)

    def all_chunks(self) -> list[Document]:
        from sqlalchemy import text

        with self.vectorstore._make_sync_session() as session:
            collection = self.vectorstore.get_collection(session)
            if collection is None:
                return []
            rows = session.execute(
                text("SELECT id, document, cmetadata FROM langchain_pg_embedding WHERE collection_id = :cid"),
                {"cid": str(collection.uuid)},
            )
            return [Document(page_content=r[1], metadata=dict(r[2] or {}), id=r[0]) for r in rows]

    def corpus_version(self):
        """Cheap fingerprint of the collection, so the BM25 index is rebuilt after another
        process (ingest.py, the API upload) changes it."""
        from sqlalchemy import text

        with self.vectorstore._make_sync_session() as session:
            collection = self.vectorstore.get_collection(session)
            if collection is None:
                return None
            row = session.execute(
                text("SELECT count(*), coalesce(sum(length(document)), 0), md5(string_agg(id, ',' ORDER BY id)) "
                     "FROM langchain_pg_embedding WHERE collection_id = :cid"),
                {"cid": str(collection.uuid)},
            ).one()
            return tuple(row)

    def cosine_scores(self, query: str, docs: list[Document]) -> list[float]:
        if not docs:
            return []
        emb = self.vectorstore.embeddings
        q = np.array(emb.embed_query(query), dtype=float)
        m = np.array(emb.embed_documents([d.page_content for d in docs]), dtype=float)
        q = q / max(np.linalg.norm(q), 1e-12)
        m = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)
        return [float(x) for x in m @ q]

    def replace_source(self, source: str, chunks: list[Document]) -> int:
        """Delete every chunk of `source`, then add `chunks`. Makes re-ingestion idempotent."""
        from sqlalchemy import text

        with self.vectorstore._make_sync_session() as session:
            collection = self.vectorstore.get_collection(session)
            if collection is not None:
                session.execute(
                    text(
                        "DELETE FROM langchain_pg_embedding "
                        "WHERE collection_id = :cid AND cmetadata->>'source' = :source"
                    ),
                    {"cid": str(collection.uuid), "source": source},
                )
                session.commit()
        if chunks:
            self.vectorstore.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
        return len(chunks)

    def list_sources(self) -> list[str]:
        from sqlalchemy import text

        with self.vectorstore._make_sync_session() as session:
            collection = self.vectorstore.get_collection(session)
            if collection is None:
                return []
            rows = session.execute(
                text(
                    "SELECT DISTINCT cmetadata->>'source' FROM langchain_pg_embedding "
                    "WHERE collection_id = :cid ORDER BY 1"
                ),
                {"cid": str(collection.uuid)},
            )
            return [r[0] for r in rows if r[0]]

    def sample_chunks(self, limit: int = 60) -> list[Document]:
        """Up to `limit` chunks spread evenly over every source, in reading order (for the topic map)."""
        from sqlalchemy import text

        with self.vectorstore._make_sync_session() as session:
            collection = self.vectorstore.get_collection(session)
            if collection is None:
                return []
            rows = session.execute(
                text(
                    "SELECT id, document, cmetadata FROM langchain_pg_embedding WHERE collection_id = :cid "
                    "ORDER BY cmetadata->>'source', (cmetadata->>'chunk_index')::int"
                ),
                {"cid": str(collection.uuid)},
            ).fetchall()
        return [Document(page_content=r[1], metadata=r[2] or {}, id=r[0]) for r in _spread(rows, limit)]


class MemoryChunkStore:
    def __init__(self, chunks: list[Document], embeddings=None):
        self.embeddings = embeddings or get_embeddings()
        self.chunks = list(chunks)
        self.by_id = {c.metadata["chunk_id"]: c for c in self.chunks}
        self.row = {c.metadata["chunk_id"]: i for i, c in enumerate(self.chunks)}
        vectors = np.array(self.embeddings.embed_documents([c.page_content for c in self.chunks]), dtype=float)
        self.matrix = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)

    def search(self, query: str, k: int = 4) -> list[Document]:
        q = np.array(self.embeddings.embed_query(query), dtype=float)
        q = q / max(np.linalg.norm(q), 1e-12)
        scores = self.matrix @ q
        order = np.argsort(-scores)[: k * 2]
        docs = []
        for i in order:
            c = self.chunks[i]
            docs.append(Document(page_content=c.page_content, metadata={**c.metadata, "score": float(scores[i])}, id=c.id))
        return dedupe(docs)[:k]

    def get_by_ids(self, ids: list[str]) -> list[Document]:
        return [self.by_id[i] for i in ids if i in self.by_id]

    def sample_chunks(self, limit: int = 60) -> list[Document]:
        return _spread(self.chunks, limit)

    def all_chunks(self) -> list[Document]:
        return list(self.chunks)

    def cosine_scores(self, query: str, docs: list[Document]) -> list[float]:
        q = np.array(self.embeddings.embed_query(query), dtype=float)
        q = q / max(np.linalg.norm(q), 1e-12)
        return [float(self.matrix[self.row[d.metadata["chunk_id"]]] @ q) for d in docs]


def _spread(rows: list, limit: int) -> list:
    """`limit` items evenly spaced over rows (all of them when there are fewer)."""
    if len(rows) <= limit:
        return list(rows)
    step = len(rows) / limit
    return [rows[int(i * step)] for i in range(limit)]


_default_store = None


def get_store():
    """Process-wide pgvector store (created lazily), with hybrid search and re-ranking
    when HYBRID_SEARCH / RERANKER are on (see rag/hybrid.py)."""
    global _default_store
    if _default_store is None:
        from rag.hybrid import wrap_store

        _default_store = wrap_store(PgChunkStore())
    return _default_store
