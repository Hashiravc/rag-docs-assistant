"""Prepara la carpeta de despliegue para Hugging Face Spaces sin alterar el README de Dev.to."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

SPACE_README_CONTENT = """---
title: RAG Docs Assistant
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
---

# rag-docs-assistant

Asistente RAG (Retrieval-Augmented Generation) en español para consultar documentos PDF, TXT y Markdown con citas verificables.

## Configuración en Hugging Face Spaces

Añade `GROQ_API_KEY` en **Settings → Variables and secrets → Repository secrets** del Space para habilitar el modelo `llama-3.1-8b-instant` de Groq.
"""

RUNTIME_FILES = ("app.py", "requirements.txt", "LICENSE")
RUNTIME_DIRS = ("src", "data")


def prepare_space_bundle(root_dir: Path, output_dir: Path) -> Path:
    """Copia los archivos necesarios de ejecución y genera el README del Space."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in RUNTIME_FILES:
        src_file = root_dir / filename
        if src_file.exists():
            shutil.copy2(src_file, output_dir / filename)

    for dirname in RUNTIME_DIRS:
        src_subdir = root_dir / dirname
        if src_subdir.exists():
            shutil.copytree(
                src_subdir,
                output_dir / dirname,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

    (output_dir / "README.md").write_text(SPACE_README_CONTENT, encoding="utf-8")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el paquete listo para subir a Hugging Face Spaces."
    )
    parser.add_argument(
        "--output",
        default="space_dist",
        help="Directorio de salida para el bundle del Space (por defecto: space_dist).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    bundle_dir = prepare_space_bundle(project_root, project_root / args.output)
    print(f"Bundle de Hugging Face Space generado en: {bundle_dir}")


if __name__ == "__main__":
    main()
