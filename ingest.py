# ingest.py
# Loads PDFs, splits them into chunks, embeds them with HuggingFace
# and stores the vectors in pgvector.
#
# Re-ingesting a file replaces its old chunks instead of adding duplicates.
#
# Usage:
#   python ingest.py                     # ingest the bundled study PDFs
#   python ingest.py notes.pdf other.pdf
#   python ingest.py --reset             # drop the vector tables first (needed once
#                                        # when upgrading from the old schema)

import argparse
import os

from rag.chunking import chunk_pdf
from rag.store import PgChunkStore

DEFAULT_PDFS = ["sample.pdf", "RAG_Study_Companion_Study_Material.pdf"]


def ingest_pdf(pdf_path: str, source: str | None = None, store: PgChunkStore | None = None) -> int:
    """Chunk, embed and store one PDF. Returns the number of chunks stored."""
    source = source or os.path.basename(pdf_path)
    print(f"Loading PDF: {pdf_path} (source name: {source})")
    chunks = chunk_pdf(pdf_path, source=source)
    pages = len({c.metadata["page"] for c in chunks})
    print(f"Split {pages} pages into {len(chunks)} chunks")
    store = store or PgChunkStore()
    store.replace_source(source, chunks)
    print(f"Stored {len(chunks)} chunks for {source} in pgvector")
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into pgvector")
    parser.add_argument("pdfs", nargs="*", default=DEFAULT_PDFS)
    parser.add_argument("--reset", action="store_true", help="drop and recreate the vector tables first")
    args = parser.parse_args()

    store = PgChunkStore()
    if args.reset:
        print("Dropping vector tables...")
        store.vectorstore.drop_tables()
        store = PgChunkStore()
    for pdf in args.pdfs:
        ingest_pdf(pdf, store=store)
    print("Done! Sources in the database:", ", ".join(store.list_sources()))


if __name__ == "__main__":
    main()
