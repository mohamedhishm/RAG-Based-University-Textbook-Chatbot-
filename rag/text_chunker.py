"""Split extracted PDF text into overlapping LangChain documents.

Each page is split separately so every chunk keeps the exact page number of
the page it came from. Chunk size and overlap are configurable.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.pdf_processor import ExtractedDocument


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split an extracted PDF into overlapping chunks with page metadata.

    Args:
        document: Result of :func:`rag.pdf_processor.extract_pdf`.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared by neighbouring chunks.

    Returns:
        A list of LangChain ``Document`` objects. Each document stores
        ``source`` (file name), ``page`` (1-based page number), and
        ``chunk_index`` (position in the full list) in its metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator=True,
    )

    chunks: list[Document] = []
    for page in document.pages:
        if not page.text:
            continue
        for piece in splitter.split_text(page.text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "source": document.filename,
                        "page": page.number,
                        "chunk_index": len(chunks),
                    },
                )
            )
    return chunks
