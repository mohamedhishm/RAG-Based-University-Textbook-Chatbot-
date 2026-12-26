"""Embedding generation with Hugging Face Sentence Transformers.

The embedding model is wrapped in :class:`EmbeddingModel`, which adds a small
in-memory cache so identical texts are never embedded twice.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingError(Exception):
    """Raised when the embedding model cannot be loaded or used."""


class EmbeddingModel:
    """Thin wrapper around a LangChain Hugging Face embedding model."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        """Load the Sentence Transformers model.

        Args:
            model_name: Hugging Face model id, for example
                ``sentence-transformers/all-MiniLM-L6-v2``.
            device: ``cpu`` or ``cuda``.

        Raises:
            EmbeddingError: The model could not be downloaded or loaded.
        """
        self.model_name = model_name
        self.device = device
        self._cache: dict[str, list[float]] = {}
        try:
            self._model = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
            )
        except Exception as exc:
            raise EmbeddingError(
                f"The embedding model '{model_name}' could not be loaded. Check your "
                "internet connection for the first download, then restart the app. "
                f"Details: {exc}"
            ) from exc

    @staticmethod
    def _digest(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        text_list = list(texts)
        missing = [text for text in text_list if self._digest(text) not in self._cache]
        if missing:
            try:
                new_vectors = self._model.embed_documents(missing)
            except Exception as exc:
                raise EmbeddingError(f"Embedding generation failed. Details: {exc}") from exc
            for text, vector in zip(missing, new_vectors):
                self._cache[self._digest(text)] = vector
        return [self._cache[self._digest(text)] for text in text_list]

    def embed_query(self, text: str) -> list[float]:
        """Return the embedding vector of a single question."""
        digest = self._digest(text)
        cached = self._cache.get(digest)
        if cached is not None:
            return cached
        try:
            vector = self._model.embed_query(text)
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed. Details: {exc}") from exc
        self._cache[digest] = vector
        return vector
