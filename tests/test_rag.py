"""Pruebas unitarias para la cadena RAG con LLM mockeado."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from src.rag import NO_CONTEXT_RESPONSE, RAGPipeline, SYSTEM_PROMPT
from src.vectorstore import RetrievedChunk


def _build_mock_groq_client(reply_text: str) -> MagicMock:
    client = MagicMock()
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply_text))]
    )
    client.chat.completions.create.return_value = completion
    return client


def test_rag_returns_no_context_when_vectorstore_is_empty() -> None:
    """Si no hay fragmentos recuperados, debe responder sin llamar al LLM."""
    mock_vectorstore = MagicMock()
    mock_vectorstore.search.return_value = []
    mock_llm = _build_mock_groq_client("Respuesta que no debería usarse")

    pipeline = RAGPipeline(vectorstore=mock_vectorstore, llm_client=mock_llm, top_k=4)
    response = pipeline.ask("¿Cuál es la receta de la paella?")

    assert response.answer == NO_CONTEXT_RESPONSE
    assert response.sources == []
    mock_llm.chat.completions.create.assert_not_called()


def test_rag_filters_low_relevance_chunks_and_skips_llm() -> None:
    """Si todos los fragmentos quedan bajo el umbral, responde sin contexto."""
    mock_vectorstore = MagicMock()
    mock_vectorstore.search.return_value = [
        RetrievedChunk(
            text="Texto poco relacionado",
            source="guia.md",
            page=1,
            chunk_index=0,
            score=0.20,
        )
    ]
    mock_llm = _build_mock_groq_client("No debería llamarse")

    pipeline = RAGPipeline(
        vectorstore=mock_vectorstore,
        llm_client=mock_llm,
        min_relevance_score=0.50,
    )
    response = pipeline.ask("Pregunta fuera de dominio")

    assert response.answer == NO_CONTEXT_RESPONSE
    assert response.sources == []
    mock_llm.chat.completions.create.assert_not_called()


def test_rag_handles_llm_explicit_no_context_response() -> None:
    """Si el LLM indica que no encontró información, limpia las fuentes citadas."""
    chunks = [
        RetrievedChunk(
            text="Acme Cloud ofrece soporte de lunes a viernes.",
            source="manual_soporte_acme.txt",
            page=1,
            chunk_index=0,
            score=0.72,
        )
    ]
    mock_vectorstore = MagicMock()
    mock_vectorstore.search.return_value = chunks
    mock_llm = _build_mock_groq_client(NO_CONTEXT_RESPONSE)

    pipeline = RAGPipeline(vectorstore=mock_vectorstore, llm_client=mock_llm)
    response = pipeline.ask("¿Quién ganó el mundial de 1998?")

    assert response.answer == NO_CONTEXT_RESPONSE
    assert response.sources == []
    mock_llm.chat.completions.create.assert_called_once()


def test_rag_uses_context_and_returns_cited_sources() -> None:
    """Con contexto válido, invoca Groq con el prompt del sistema y devuelve fuentes."""
    chunks = [
        RetrievedChunk(
            text="La Severidad 1 tiene un SLA de primera respuesta de 15 minutos.",
            source="manual_soporte_acme.txt",
            page=1,
            chunk_index=0,
            score=0.91,
        )
    ]
    mock_vectorstore = MagicMock()
    mock_vectorstore.search.return_value = chunks
    mock_llm = _build_mock_groq_client(
        "El tiempo máximo de primera respuesta para Severidad 1 es de 15 minutos "
        "[manual_soporte_acme.txt, pág. 1]."
    )

    pipeline = RAGPipeline(
        vectorstore=mock_vectorstore,
        llm_client=mock_llm,
        model="llama-3.1-8b-instant",
        top_k=4,
    )
    response = pipeline.ask("¿Cuál es el SLA para Severidad 1?")

    assert "15 minutos" in response.answer
    assert response.sources == chunks

    mock_vectorstore.search.assert_called_once_with(
        "¿Cuál es el SLA para Severidad 1?",
        top_k=4,
    )
    call_kwargs = mock_llm.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "llama-3.1-8b-instant"
    messages = call_kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "15 minutos" in messages[1]["content"]
    assert "manual_soporte_acme.txt" in messages[1]["content"]
