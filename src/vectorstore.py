"""Almacenamiento y búsqueda vectorial con ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

from src.embeddings import EmbeddingProvider
from src.ingest import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """Fragmento recuperado del vector store junto con su puntuación de similitud."""

    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class VectorStore:
    """Gestiona una colección de ChromaDB en memoria o persistente en disco."""

    def __init__(
        self,
        embedding_model: EmbeddingProvider,
        collection_name: str = "rag_docs",
        persist_dir: str | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.persist_dir = persist_dir

        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Indexa una lista de `DocumentChunk` en lotes usando upsert."""
        if not chunks:
            return 0

        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = self.embedding_model.embed_documents(texts)
            self._collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[
                    {
                        "source": chunk.source,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                    }
                    for chunk in batch
                ],
            )
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Recupera los `top_k` fragmentos más similares a la consulta."""
        cleaned_query = query.strip()
        total = self.count()
        if not cleaned_query or total == 0:
            return []

        query_embedding = self.embedding_model.embed_query(cleaned_query)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            meta = meta or {}
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    text=doc,
                    source=str(meta.get("source", "desconocido")),
                    page=int(meta.get("page", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=score,
                )
            )
        return retrieved

    def list_sources(self) -> list[str]:
        """Lista los nombres únicos de documentos indexados actualmente."""
        if self.count() == 0:
            return []
        data = self._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        return sorted(
            {str(m["source"]) for m in metadatas if m and "source" in m}
        )

    def count(self) -> int:
        """Devuelve el total de fragmentos almacenados en la colección."""
        return int(self._collection.count())

    def clear(self) -> None:
        """Elimina todos los fragmentos y reinicia la colección."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()
