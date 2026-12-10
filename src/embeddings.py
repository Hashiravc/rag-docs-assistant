"""Generación de embeddings semánticos con SentenceTransformers."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol
from zlib import crc32

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbeddingProvider(Protocol):
    """Interfaz mínima para proveedores de embeddings (real o mock en tests)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Convierte una lista de documentos en vectores densos."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Convierte una consulta de usuario en un vector denso."""
        ...


class EmbeddingModel:
    """Wrapper sobre `SentenceTransformer` con soporte para prefijos de modelos E5."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._is_e5 = "e5" in model_name.lower()

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Genera embeddings normalizados para fragmentos de documentos."""
        if not texts:
            return []
        prepared = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        vectors = self._get_model().encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Genera un embedding normalizado para una pregunta."""
        prepared = f"query: {query}" if self._is_e5 else query
        vector = self._get_model().encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str = "intfloat/multilingual-e5-small",
) -> EmbeddingProvider:
    """Devuelve una instancia cacheada del proveedor de embeddings."""
    if model_name == "lexical-hash":
        return LexicalHashEmbedding()
    return EmbeddingModel(model_name=model_name)


class LexicalHashEmbedding:
    """Representa palabras mediante un vector de frecuencia de tamaño fijo."""

    def embed_query(self, query: str) -> list[float]:
        vector = [0.0] * 4096
        for token in re.findall(r"\w+", query.casefold()):
            vector[crc32(token.encode("utf-8")) % len(vector)] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]
