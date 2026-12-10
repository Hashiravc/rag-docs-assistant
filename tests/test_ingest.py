"""Pruebas unitarias para la ingesta y segmentación (chunking) de documentos."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingest import chunk_text, ingest_directory, ingest_files


def test_chunk_text_respects_size_and_overlap() -> None:
    """Verifica que `chunk_text` divida textos largos con chunk=800 y overlap=120."""
    paragraphs = [
        f"Párrafo {i}: " + ("información técnica de prueba sobre sistemas RAG " * 4)
        for i in range(18)
    ]
    long_text = "\n\n".join(paragraphs)
    assert len(long_text) > 1800

    chunks = chunk_text(
        text=long_text,
        source="arquitectura.md",
        page=1,
        chunk_size=800,
        chunk_overlap=120,
    )

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert len(chunk.text) <= 800
        assert chunk.source == "arquitectura.md"
        assert chunk.page == 1
        assert chunk.chunk_index == idx
        assert chunk.id == f"arquitectura.md::p1::c{idx}"

    # Comprueba que exista solapamiento real entre chunks consecutivos
    first_tail = chunks[0].text[-80:]
    assert any(word in chunks[1].text for word in first_tail.split() if len(word) > 5)


def test_chunk_text_empty_returns_empty_list() -> None:
    """Un texto vacío o solo con espacios no debe generar chunks."""
    assert chunk_text("   \n\t  ", source="vacio.txt") == []


def test_ingest_files_supports_txt_and_md(tmp_path: Path) -> None:
    """Comprueba la ingesta de archivos TXT y MD preservando metadatos."""
    txt_file = tmp_path / "notas.txt"
    md_file = tmp_path / "guia.md"
    txt_file.write_text("Contenido en texto plano sobre SLA.", encoding="utf-8")
    md_file.write_text("# Título\n\nContenido en Markdown sobre embeddings.", encoding="utf-8")

    chunks = ingest_files([txt_file, md_file], chunk_size=800, chunk_overlap=120)

    assert len(chunks) == 2
    assert {c.source for c in chunks} == {"notas.txt", "guia.md"}
    assert all(c.page == 1 for c in chunks)


def test_ingest_sample_directory_includes_pdf() -> None:
    """Verifica que los documentos de ejemplo en data/ (incluyendo PDF) se ingieran bien."""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    chunks = ingest_directory(data_dir, chunk_size=800, chunk_overlap=120)

    sources = {c.source for c in chunks}
    assert "guia_rag_arquitectura.md" in sources
    assert "manual_soporte_acme.txt" in sources
    assert "politicas_internas_acme.pdf" in sources

    pdf_pages = {c.page for c in chunks if c.source == "politicas_internas_acme.pdf"}
    assert pdf_pages == {1, 2}


def test_ingest_rejects_unsupported_extension_and_missing_file(tmp_path: Path) -> None:
    """Debe fallar con ValueError en extensiones no válidas y FileNotFoundError si falta."""
    bad_file = tmp_path / "imagen.png"
    bad_file.write_bytes(b"fake")

    with pytest.raises(ValueError, match="Formato no soportado"):
        ingest_files([bad_file])

    with pytest.raises(FileNotFoundError):
        ingest_files([tmp_path / "no_existe.txt"])
