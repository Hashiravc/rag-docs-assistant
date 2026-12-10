"""Orquestación del pipeline RAG: recuperación de contexto y generación con Groq."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from src.vectorstore import RetrievedChunk, VectorStore

NO_CONTEXT_RESPONSE = "No encontré eso en los documentos"

SYSTEM_PROMPT = (
    "Eres un asistente técnico preciso que responde preguntas en español.\n"
    "REGLAS ESTRICTAS:\n"
    "1. Responde ÚNICAMENTE utilizando la información presente en el CONTEXTO proporcionado.\n"
    "2. Si la respuesta no aparece explícitamente en el contexto o no hay contexto suficiente, "
    f"responde exactamente: \"{NO_CONTEXT_RESPONSE}\".\n"
    "3. No inventes datos, cifras ni supuestos basados en conocimiento externo.\n"
    "4. Cita las fuentes utilizadas al final de tu respuesta indicando archivo y página, "
    "por ejemplo: [manual.pdf, pág. 2]."
)


@dataclass(frozen=True)
class RAGResponse:
    """Resultado de una consulta RAG con respuesta generada y fragmentos citados."""

    answer: str
    sources: list[RetrievedChunk]


class RAGPipeline:
    """Conecta el `VectorStore` con el modelo de lenguaje en Groq."""

    def __init__(
        self,
        vectorstore: VectorStore,
        llm_client: Any | None = None,
        model: str = "llama-3.1-8b-instant",
        top_k: int = 4,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        min_relevance_score: float = 0.0,
        api_key: str | None = None,
    ) -> None:
        self.vectorstore = vectorstore
        self._llm_client = llm_client
        self.model = model
        self.top_k = top_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.min_relevance_score = min_relevance_score
        self._api_key = api_key

    def _get_llm_client(self) -> Any:
        if self._llm_client is not None:
            return self._llm_client

        resolved_key = (self._api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not resolved_key:
            raise RuntimeError(
                "Falta la variable de entorno GROQ_API_KEY. "
                "Configúrala en tu archivo .env o en los Secrets del entorno."
            )
        from groq import Groq

        self._llm_client = Groq(api_key=resolved_key)
        return self._llm_client

    @staticmethod
    def _build_context(chunks: list[RetrievedChunk]) -> str:
        blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            header = (
                f"[Fragmento {idx} | Fuente: {chunk.source} | "
                f"Página: {chunk.page} | Similitud: {chunk.score:.2f}]"
            )
            blocks.append(f"{header}\n{chunk.text}")
        return "\n\n---\n\n".join(blocks)

    def ask(self, question: str) -> RAGResponse:
        """Ejecuta recuperación top-k y consulta al LLM con el contexto obtenido."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return RAGResponse(answer=NO_CONTEXT_RESPONSE, sources=[])

        chunks = self.vectorstore.search(cleaned_question, top_k=self.top_k)
        if self.min_relevance_score > 0.0:
            chunks = [c for c in chunks if c.score >= self.min_relevance_score]

        if not chunks:
            return RAGResponse(answer=NO_CONTEXT_RESPONSE, sources=[])

        context = self._build_context(chunks)
        user_prompt = (
            f"CONTEXTO:\n{context}\n\n"
            f"PREGUNTA:\n{cleaned_question}\n\n"
            "RESPUESTA:"
        )

        client = self._get_llm_client()
        completion = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        answer = (completion.choices[0].message.content or "").strip()
        if not answer or NO_CONTEXT_RESPONSE.lower() in answer.lower():
            return RAGResponse(answer=NO_CONTEXT_RESPONSE, sources=[])

        return RAGResponse(answer=answer, sources=chunks)
