"""FAISS vector database management.

Embeddings are L2-normalised before they are stored. The index uses the inner
product metric, so a similarity score is the cosine similarity between the
question and the chunk. Scores range from -1 to 1; higher means more similar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np
from langchain_core.documents import Document


class VectorStoreError(Exception):
    """Raised on invalid vector store operations."""


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk and its similarity score."""

    document: Document
    score: float


class FAISSVectorStore:
    """In-memory FAISS index that keeps the document metadata of each vector."""

    def __init__(self) -> None:
        self._index: faiss.Index | None = None
        self._documents: list[Document] = []
        self._dimension: int = 0

    @property
    def is_ready(self) -> bool:
        """True when the index contains at least one vector."""
        return self._index is not None and self._index.ntotal > 0

    @property
    def size(self) -> int:
        """Number of vectors stored in the index."""
        return int(self._index.ntotal) if self._index is not None else 0

    @property
    def dimension(self) -> int:
        """Dimension of the stored embedding vectors."""
        return self._dimension

    def build(self, documents: Sequence[Document], embeddings: Sequence[Sequence[float]]) -> None:
        """Create a fresh index from documents and their embeddings.

        Args:
            documents: Chunks that must have the same length as ``embeddings``.
            embeddings: Embedding vector for each chunk.

        Raises:
            VectorStoreError: Inputs are empty or have inconsistent shapes.
        """
        if not documents:
            raise VectorStoreError("Cannot build a vector index without documents.")
        if len(documents) != len(embeddings):
            raise VectorStoreError(
                "The number of documents and embeddings must be the same "
                f"({len(documents)} documents, {len(embeddings)} embeddings)."
            )

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] == 0:
            raise VectorStoreError("Embeddings must be a non-empty 2-D matrix.")

        # Normalise rows so the inner product equals cosine similarity.
        faiss.normalize_L2(vectors)
        dimension = int(vectors.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)

        self._index = index
        self._documents = list(documents)
        self._dimension = dimension

    def similarity_search(
        self, query_embedding: Sequence[float], top_k: int = 4
    ) -> list[SearchResult]:
        """Return the ``top_k`` most similar chunks, best match first.

        Args:
            query_embedding: Embedding vector of the student question.
            top_k: Number of chunks to retrieve.

        Raises:
            VectorStoreError: The index is empty or the query has a wrong shape.
        """
        if not self.is_ready or self._index is None:
            raise VectorStoreError("The vector index is empty. Index a PDF chapter first.")
        if top_k < 1:
            raise VectorStoreError("top_k must be at least 1.")

        query = np.asarray([query_embedding], dtype=np.float32)
        if query.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query embedding has dimension {query.shape[1]}, "
                f"but the index expects {self._dimension}."
            )
        faiss.normalize_L2(query)

        k = min(top_k, self.size)
        scores, indices = self._index.search(query, k)

        results: list[SearchResult] = []
        for score, position in zip(scores[0], indices[0]):
            if position < 0:
                continue
            results.append(SearchResult(document=self._documents[int(position)], score=float(score)))
        return results
