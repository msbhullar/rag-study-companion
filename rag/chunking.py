# rag/chunking.py
# Loads a PDF and splits it into chunks with stable ids and position metadata.
# The metadata (source, page, chunk_index) is what makes neighbour lookups,
# citations and evaluation possible.

import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE


def make_chunk_id(source: str, chunk_index: int) -> str:
    return f"{source}::{chunk_index:05d}"


def get_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
    )


def load_pages(pdf_path: str) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader

    return PyPDFLoader(pdf_path).load()


def split_pages(pages: list[Document], source: str) -> list[Document]:
    """Split page documents into chunks numbered in reading order.

    Each chunk gets metadata:
      source       file name the chunk came from
      page         1-based page number (PyPDFLoader is 0-based)
      chunk_index  position of the chunk within its source
      chunk_id     "<source>::<chunk_index>", also used as the vector-store id
    """
    chunks = get_splitter().split_documents(pages)
    out = []
    for i, chunk in enumerate(chunks):
        page = int(chunk.metadata.get("page", 0)) + 1
        chunk_id = make_chunk_id(source, i)
        out.append(
            Document(
                page_content=chunk.page_content,
                metadata={"source": source, "page": page, "chunk_index": i, "chunk_id": chunk_id},
                id=chunk_id,
            )
        )
    return out


def chunk_pdf(pdf_path: str, source: str | None = None) -> list[Document]:
    source = source or os.path.basename(pdf_path)
    return split_pages(load_pages(pdf_path), source)


def chunk_sections(sections: list[tuple[int, str]], source: str, extra: dict | None = None) -> list[Document]:
    """Chunk text that is already split into numbered sections (slides, pages, or a whole note as section 1).
    The section number is stored as `page`, so citations read "slide 4" style positions the same way."""
    pages = [Document(page_content=text, metadata={"page": n - 1}) for n, text in sections if text and text.strip()]
    chunks = split_pages(pages, source)
    if extra:
        for c in chunks:
            c.metadata.update(extra)
    return chunks


def pptx_slides(data: bytes) -> list[tuple[int, str]]:
    """(slide number, text) for each slide of a .pptx file, speaker notes included."""
    import io

    from pptx import Presentation

    slides = []
    for i, slide in enumerate(Presentation(io.BytesIO(data)).slides, start=1):
        parts = [shape.text_frame.text for shape in slide.shapes if shape.has_text_frame and shape.text_frame.text]
        for shape in slide.shapes:
            if shape.has_table:
                parts += [" | ".join(cell.text for cell in row.cells) for row in shape.table.rows]
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text:
            parts.append("Notes: " + slide.notes_slide.notes_text_frame.text)
        slides.append((i, "\n".join(parts)))
    return slides


def pdf_pages(data: bytes) -> list[tuple[int, str]]:
    import io

    from pypdf import PdfReader

    return [(i, page.extract_text() or "") for i, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1)]
