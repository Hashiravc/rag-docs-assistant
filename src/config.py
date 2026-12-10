"""Configuración centralizada de la aplicación mediante variables de entorno."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Parámetros de configuración de rag-docs-assistant."""

    groq_api_key: str
    groq_model: str = "llama-3.1-8b-instant"
    embedding_model: str = "intfloat/multilingual-e5-small"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    chroma_persist_dir: str | None = None
    chroma_collection: str = "rag_docs"
    data_dir: Path = BASE_DIR / "data"
    temperature: float = 0.1
    max_tokens: int = 1024
    min_relevance_score: float = 0.0


def get_settings() -> Settings:
    """Carga variables desde `.env` (si existe) y devuelve una instancia de `Settings`."""
    load_dotenv()

    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "").strip() or None
    data_dir_env = os.getenv("DATA_DIR", "").strip()
    data_dir = Path(data_dir_env) if data_dir_env else BASE_DIR / "data"

    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip(),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
        ).strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        top_k=int(os.getenv("TOP_K", "4")),
        chroma_persist_dir=persist_dir,
        chroma_collection=os.getenv("CHROMA_COLLECTION", "rag_docs").strip(),
        data_dir=data_dir,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
        min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.0")),
    )
