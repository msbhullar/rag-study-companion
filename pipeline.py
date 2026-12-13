# pipeline.py
# The ingestion pipeline as Dagster assets: raw pages -> chunks -> pgvector.
# Each asset passes its output to the next one, so the PDF is loaded and split once.
#
# Run: dagster dev -f pipeline.py   (set PDF_PATHS to a comma-separated list to change the files)

import os

from dagster import Definitions, MaterializeResult, MetadataValue, Output, asset

from rag.chunking import load_pages, split_pages
from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, EMBEDDING_MODEL
from rag.store import PgChunkStore

PDF_PATHS = [p.strip() for p in os.getenv("PDF_PATHS", "sample.pdf,RAG_Study_Companion_Study_Material.pdf").split(",") if p.strip()]


@asset(description="Loads raw pages from the PDF documents")
def raw_documents():
    pages = {path: load_pages(path) for path in PDF_PATHS}
    return Output(
        pages,
        metadata={
            "page_count": MetadataValue.int(sum(len(p) for p in pages.values())),
            "source_files": MetadataValue.text(", ".join(PDF_PATHS)),
        },
    )


@asset(description="Splits pages into chunks with source, page and chunk_index metadata")
def chunked_documents(raw_documents):
    chunks = {path: split_pages(pages, os.path.basename(path)) for path, pages in raw_documents.items()}
    return Output(
        chunks,
        metadata={
            "chunk_count": MetadataValue.int(sum(len(c) for c in chunks.values())),
            "chunk_size": MetadataValue.int(CHUNK_SIZE),
            "chunk_overlap": MetadataValue.int(CHUNK_OVERLAP),
        },
    )


@asset(description="Embeds chunks and stores them in pgvector (replacing older copies of each file)")
def vector_embeddings(chunked_documents):
    store = PgChunkStore()
    stored = sum(store.replace_source(os.path.basename(path), chunks) for path, chunks in chunked_documents.items())
    return MaterializeResult(
        metadata={
            "chunks_stored": MetadataValue.int(stored),
            "embedding_model": MetadataValue.text(EMBEDDING_MODEL),
            "collection": MetadataValue.text(COLLECTION_NAME),
            "database": MetadataValue.text("pgvector"),
        }
    )


defs = Definitions(assets=[raw_documents, chunked_documents, vector_embeddings])
