"""Relevant context retrieval and the out-of-scope relevance gate.

The retriever embeds the question, ranks all indexed chunks by cosine
similarity, keeps the top-k chunks, and applies two refinements:

1. Relevance gate (no LLM): the best similarity score must reach
   ``min_relevance_score``. Questions below it are rejected as out of scope
   before any LLM call.
2. Neighbour expansion (optional, on by default): sentences are often split
   across two neighbouring chunks. When the chunk before or after a retrieved
   chunk is on the same page and still reasonably similar to the question, its
   text is merged into the retrieved passage. The primary chunk stays first in
   the reference display, and the LLM receives the continuous text.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from rag.embeddings import EmbeddingModel
from rag.vector_store import FAISSVectorStore, SearchResult


class RetrieverError(Exception):
    """Raised when retrieval cannot be performed."""


@dataclass(frozen=True)
class RetrievalResult:
    """Retrieved chunks plus the result of the relevance gate."""

    question: str
    matches: list[SearchResult]
    top_score: float
    is_in_scope: bool

    @property
    def pages(self) -> list[int]:
        """Page numbers of the retrieved chunks, most relevant first."""
        seen: list[int] = []
        for match in self.matches:
            page = int(match.document.metadata.get("page", 0))
            if page not in seen:
                seen.append(page)
        return seen


def merge_chunk_texts(texts: list[str], max_overlap: int = 200) -> str:
    """Join neighbouring chunks and remove the overlapping text between them."""
    merged = texts[0]
    for text in texts[1:]:
        limit = min(max_overlap, len(merged), len(text))
        overlap = 0
        for size in range(limit, 19, -1):
            if merged.endswith(text[:size]):
                overlap = size
                break
        merged = merged + ("" if overlap else "\n") + text[overlap:]
    return merged


class Retriever:
    """Search the FAISS store for chunks that are relevant to a question."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedding_model: EmbeddingModel,
        top_k: int = 4,
        min_relevance_score: float = 0.30,
        expand_neighbors: bool = True,
        neighbor_min_score: float = 0.30,
        chunk_overlap: int = 200,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.min_relevance_score = min_relevance_score
        self.expand_neighbors = expand_neighbors
        self.neighbor_min_score = neighbor_min_score
        self.chunk_overlap = chunk_overlap

    def retrieve(self, question: str) -> RetrievalResult:
        """Retrieve top-k chunks and decide whether the question is in scope.

        Args:
            question: The student question.

        Returns:
            A :class:`RetrievalResult`. ``is_in_scope`` is False when the best
            similarity score is below ``min_relevance_score``.

        Raises:
            RetrieverError: The question is empty or the index is not ready.
        """
        question = (question or "").strip()
        if not question:
            raise RetrieverError("The question is empty.")
        if not self.vector_store.is_ready:
            raise RetrieverError("No indexed document is available for retrieval.")

        query_vector = self.embedding_model.embed_query(question)
        # Exact search over a flat index returns a score for every chunk; the
        # full ranking is needed for neighbour expansion.
        all_matches = self.vector_store.similarity_search(
            query_vector, top_k=self.vector_store.size
        )
        if not all_matches:
            raise RetrieverError("The vector search returned no results.")

        primary_matches = all_matches[: self.top_k]
        top_score = primary_matches[0].score

        if self.expand_neighbors:
            by_index = {
                int(match.document.metadata["chunk_index"]): match for match in all_matches
            }
            matches = [self._expand(match, by_index) for match in primary_matches]
        else:
            matches = primary_matches

        return RetrievalResult(
            question=question,
            matches=matches,
            top_score=top_score,
            is_in_scope=top_score >= self.min_relevance_score,
        )

    def _expand(self, primary: SearchResult, by_index: dict[int, SearchResult]) -> SearchResult:
        """Merge a retrieved chunk with similar same-page neighbour chunks."""
        metadata = primary.document.metadata
        chunk_index = int(metadata["chunk_index"])
        page = int(metadata["page"])

        window: list[SearchResult] = [primary]
        for neighbour_index in (chunk_index - 1, chunk_index + 1):
            neighbour = by_index.get(neighbour_index)
            if neighbour is None:
                continue
            neighbour_meta = neighbour.document.metadata
            if int(neighbour_meta.get("page", -1)) != page:
                continue
            if neighbour.score < self.neighbor_min_score:
                continue
            window.append(neighbour)

        if len(window) == 1:
            return primary

        window.sort(key=lambda match: int(match.document.metadata["chunk_index"]))
        merged_text = merge_chunk_texts(
            [match.document.page_content for match in window], self.chunk_overlap
        )
        merged_document = Document(
            page_content=merged_text,
            metadata={
                **metadata,
                "primary_text": primary.document.page_content,
                "window_chunks": len(window),
            },
        )
        return SearchResult(document=merged_document, score=primary.score)
