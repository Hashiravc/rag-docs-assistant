"""Pruebas unitarias para recuperación semántica en ChromaDB."""

from __future__ import annotations

import math
import uuid

from src.ingest import DocumentChunk
from src.vectorstore import VectorStore


class DeterministicKeywordEmbeddings:
    """Proveedor de embeddings determinista y liviano para pruebas unitarias."""

    VOCAB = [
        ("sla", "severidad", "respuesta", "minutos", "critica", "soporte"),
        ("vacaciones", "dias", "habiles", "permiso", "cumpleanos", "talento"),
        ("reembolso", "cancelacion", "facturacion", "ciclo", "devolucion"),
        ("chunk", "overlap", "embeddings", "chromadb", "rag", "groq"),
    ]

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = []
        for group in self.VOCAB:
            score = sum(lowered.count(term) for term in group)
            vec.append(float(score))

        # Pequeño valor base para evitar vectores nulos en textos fuera de vocabulario
        if all(v == 0.0 for v in vec):
            vec = [0.1, 0.1, 0.1, 0.1]

        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


def _make_store() -> VectorStore:
    return VectorStore(
        embedding_model=DeterministicKeywordEmbeddings(),
        collection_name=f"test_collection_{uuid.uuid4().hex}",
        persist_dir=None,
    )


def test_vectorstore_retrieves_most_relevant_chunk() -> None:
    """Verifica que `search` devuelva primero el fragmento correcto para la consulta."""
    store = _make_store()
    chunks = [
        DocumentChunk(
            id="manual.txt::p1::c0",
            text="El SLA de Severidad 1 crítica garantiza primera respuesta en 15 minutos.",
            source="manual_soporte_acme.txt",
            page=1,
            chunk_index=0,
        ),
        DocumentChunk(
            id="politicas.pdf::p1::c0",
            text="Los empleados tienen 22 días hábiles de vacaciones pagadas y día de cumpleaños.",
            source="politicas_internas_acme.pdf",
            page=1,
            chunk_index=0,
        ),
        DocumentChunk(
            id="manual.txt::p1::c1",
            text="El reembolso por cancelación aplica dentro de los primeros 14 días de facturación.",
            source="manual_soporte_acme.txt",
            page=1,
            chunk_index=1,
        ),
        DocumentChunk(
            id="guia.md::p1::c0",
            text="Usamos chunk size 800, overlap 120, embeddings en ChromaDB y LLM Groq.",
            source="guia_rag_arquitectura.md",
            page=1,
            chunk_index=0,
        ),
    ]

    inserted = store.add_chunks(chunks)
    assert inserted == 4
    assert store.count() == 4

    sla_results = store.search("¿Cuál es la respuesta SLA para severidad crítica?", top_k=2)
    assert len(sla_results) == 2
    assert sla_results[0].source == "manual_soporte_acme.txt"
    assert "15 minutos" in sla_results[0].text

    vac_results = store.search("¿Cuántos días de vacaciones corresponden?", top_k=2)
    assert vac_results[0].source == "politicas_internas_acme.pdf"
    assert "22 días hábiles" in vac_results[0].text


def test_vectorstore_list_sources_and_clear() -> None:
    """Comprueba listado de fuentes, conteo y limpieza total de la colección."""
    store = _make_store()
    assert store.search("cualquier pregunta") == []
    assert store.list_sources() == []

    store.add_chunks(
        [
            DocumentChunk(
                id="b.txt::p1::c0",
                text="Documento B sobre soporte.",
                source="b.txt",
                page=1,
                chunk_index=0,
            ),
            DocumentChunk(
                id="a.md::p1::c0",
                text="Documento A sobre RAG.",
                source="a.md",
                page=1,
                chunk_index=0,
            ),
        ]
    )

    assert store.list_sources() == ["a.md", "b.txt"]
    assert store.count() == 2

    store.clear()
    assert store.count() == 0
    assert store.list_sources() == []
