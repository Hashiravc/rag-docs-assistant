"""Carga de documentos (PDF, TXT, MD) y segmentación en chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class DocumentChunk:
    """Representa un fragmento de texto extraído de un documento."""

    id: str
    text: str
    source: str
    page: int
    chunk_index: int


def extract_text_from_pdf(file_path: Path) -> list[tuple[str, int]]:
    """Extrae texto por página desde un archivo PDF."""
    reader = PdfReader(str(file_path))
    pages: list[tuple[str, int]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = raw_text.strip()
        if cleaned:
            pages.append((cleaned, page_num))
    return pages


def extract_text_from_text_file(file_path: Path) -> list[tuple[str, int]]:
    """Lee un archivo de texto plano (.txt o .md) con respaldo de codificación."""
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = file_path.read_text(encoding="latin-1")

    cleaned = content.strip()
    return [(cleaned, 1)] if cleaned else []


def load_document(file_path: str | Path) -> list[tuple[str, int]]:
    """Carga un documento soportado y devuelve pares `(texto, página)`."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Formato no soportado '{suffix}'. Formatos válidos: {supported}"
        )

    if suffix == ".pdf":
        return extract_text_from_pdf(path)
    return extract_text_from_text_file(path)


def chunk_text(
    text: str,
    source: str,
    page: int = 1,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Divide un texto en fragmentos usando `RecursiveCharacterTextSplitter`."""
    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    splits = splitter.split_text(text)
    chunks: list[DocumentChunk] = []
    for idx, split in enumerate(splits):
        cleaned = split.strip()
        if not cleaned:
            continue
        chunk_id = f"{source}::p{page}::c{idx}"
        chunks.append(
            DocumentChunk(
                id=chunk_id,
                text=cleaned,
                source=source,
                page=page,
                chunk_index=idx,
            )
        )
    return chunks


def ingest_files(
    file_paths: Sequence[str | Path],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Procesa una lista de rutas y devuelve todos sus chunks listos para indexar."""
    all_chunks: list[DocumentChunk] = []
    for raw_path in file_paths:
        path = Path(raw_path)
        pages = load_document(path)
        for text, page_num in pages:
            page_chunks = chunk_text(
                text=text,
                source=path.name,
                page=page_num,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_chunks.extend(page_chunks)
    return all_chunks


def ingest_directory(
    directory: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Escanea una carpeta e ingesta todos los documentos soportados."""
    dir_path = Path(directory)
    if not dir_path.exists():
        return []

    files = sorted(
        p
        for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return ingest_files(files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
