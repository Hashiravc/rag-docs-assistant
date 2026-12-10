"""Interfaz web en Gradio para rag-docs-assistant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gradio as gr

from src.config import Settings, get_settings
from src.embeddings import get_embedding_model
from src.ingest import ingest_directory, ingest_files
from src.rag import RAGPipeline
from src.vectorstore import RetrievedChunk, VectorStore

CUSTOM_CSS = """
.sources-box {
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 14px;
    background: var(--background-fill-secondary);
    max-height: 440px;
    overflow-y: auto;
}
"""


class AppState:
    """Contenedor de estado compartido para la sesión de Gradio."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedding_model = get_embedding_model(settings.embedding_model)
        self.vectorstore = VectorStore(
            embedding_model=self.embedding_model,
            collection_name=settings.chroma_collection,
            persist_dir=settings.chroma_persist_dir,
        )
        self.pipeline = RAGPipeline(
            vectorstore=self.vectorstore,
            model=settings.groq_model,
            top_k=settings.top_k,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            min_relevance_score=settings.min_relevance_score,
            api_key=settings.groq_api_key or None,
        )

    def load_sample_documents(self) -> int:
        """Indexa los documentos de ejemplo ubicados en `data/`."""
        chunks = ingest_directory(
            self.settings.data_dir,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        return self.vectorstore.add_chunks(chunks)


def format_status(vectorstore: VectorStore, extra_msg: str = "") -> str:
    """Genera el resumen Markdown de documentos indexados."""
    sources = vectorstore.list_sources()
    total_chunks = vectorstore.count()
    lines = []
    if extra_msg:
        lines.append(f"**Estado:** {extra_msg}\n")
    lines.append(f"**Fragmentos indexados:** {total_chunks}")
    if sources:
        lines.append("\n**Documentos activos:**")
        for src in sources:
            lines.append(f"- `{src}`")
    else:
        lines.append("\n_No hay documentos indexados todavía._")
    return "\n".join(lines)


def format_sources_markdown(sources: list[RetrievedChunk]) -> str:
    """Formatea los fragmentos recuperados para mostrarlos junto a la respuesta."""
    if not sources:
        return (
            "_No se recuperaron fragmentos relevantes para esta consulta "
            "(o la respuesta no se encontró en los documentos)._"
        )

    blocks = ["### Fragmentos citados\n"]
    for idx, chunk in enumerate(sources, start=1):
        blocks.append(
            f"**{idx}. `{chunk.source}`** · Página `{chunk.page}` · "
            f"Similitud `{chunk.score:.2f}`\n\n"
            f"> {chunk.text.replace(chr(10), chr(10) + '> ')}\n"
        )
    return "\n---\n".join(blocks)


def create_demo(state: AppState | None = None) -> gr.Blocks:
    """Construye la aplicación Gradio lista para lanzar o testear."""
    public_demo = os.getenv("PUBLIC_DEMO") == "1"
    if state is None:
        settings = get_settings()
        state = AppState(settings)
        if state.vectorstore.count() == 0:
            state.load_sample_documents()

    def handle_upload(files: list[Any] | None) -> str:
        if not files:
            return format_status(
                state.vectorstore,
                "Selecciona al menos un archivo PDF, TXT o MD.",
            )
        paths = [Path(f.name if hasattr(f, "name") else str(f)) for f in files]
        try:
            chunks = ingest_files(
                paths,
                chunk_size=state.settings.chunk_size,
                chunk_overlap=state.settings.chunk_overlap,
            )
            added = state.vectorstore.add_chunks(chunks)
            return format_status(
                state.vectorstore,
                f"Se indexaron {added} fragmentos desde {len(paths)} archivo(s).",
            )
        except Exception as exc:
            return format_status(state.vectorstore, f"Error al procesar archivos: {exc}")

    def handle_load_samples() -> str:
        added = state.load_sample_documents()
        return format_status(
            state.vectorstore,
            f"Documentos de ejemplo cargados ({added} fragmentos).",
        )

    def handle_clear_kb() -> tuple[str, list[dict[str, str]], str]:
        state.vectorstore.clear()
        return (
            format_status(state.vectorstore, "Base de conocimiento vaciada."),
            [],
            "_Sube o carga documentos para comenzar a preguntar._",
        )

    def handle_chat(
        message: str,
        history: list[dict[str, str]] | None,
    ) -> tuple[str, list[dict[str, str]], str]:
        history = list(history or [])
        question = (message or "").strip()
        if not question:
            return "", history, "_Escribe una pregunta para consultar los documentos._"

        try:
            rag_result = state.pipeline.ask(question)
            answer_text = rag_result.answer
            sources_md = format_sources_markdown(rag_result.sources)
        except Exception as exc:
            answer_text = f"No se pudo completar la consulta: {exc}"
            sources_md = "_Sin fuentes disponibles debido a un error de configuración o API._"

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer_text})
        return "", history, sources_md

    def handle_clear_chat() -> tuple[list[dict[str, str]], str]:
        return [], "_Conversación reiniciada._"

    with gr.Blocks(title="rag-docs-assistant") as demo:
        gr.Markdown(
            "# rag-docs-assistant\n"
            + (
                "Consulta los documentos de ejemplo y revisa las fuentes citadas."
                if public_demo
                else "Asistente RAG con ChromaDB y Groq. "
                "Sube tus documentos PDF, TXT o MD y haz preguntas con citas verificables."
            )
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=290):
                gr.Markdown("### 1. Documentos")
                if not public_demo:
                    file_input = gr.File(
                        label="Subir archivos (.pdf, .txt, .md)",
                        file_count="multiple",
                        file_types=[".pdf", ".txt", ".md"],
                    )
                    upload_btn = gr.Button("Indexar documentos", variant="primary")
                    with gr.Row():
                        samples_btn = gr.Button("Cargar ejemplos")
                        clear_kb_btn = gr.Button("Limpiar base", variant="stop")

                status_md = gr.Markdown(
                    value=format_status(
                        state.vectorstore,
                        "Documentos de ejemplo listos para consultar.",
                    )
                )

            with gr.Column(scale=2):
                gr.Markdown("### 2. Pregunta a tus documentos")
                chatbot = gr.Chatbot(
                    label="Chat RAG",
                    height=390,
                )
                with gr.Row():
                    question_input = gr.Textbox(
                        label="Tu pregunta",
                        placeholder="Ej: ¿Cuál es el tiempo de respuesta SLA para Severidad 1?",
                        scale=4,
                        show_label=False,
                    )
                    send_btn = gr.Button("Enviar", variant="primary", scale=1)

                with gr.Row():
                    clear_chat_btn = gr.Button("Limpiar chat", size="sm")

                gr.Examples(
                    examples=[
                        ["¿Cuál es el SLA de primera respuesta para Severidad 1?"],
                        ["¿Cuántos días tengo para pedir un reembolso del 100% en Acme Cloud?"],
                        ["¿Qué parámetros de chunk_size y chunk_overlap usa rag-docs-assistant?"],
                        ["¿Cuántos días de vacaciones corresponden por año en Acme?"],
                        ["¿Cuál es la receta tradicional de la paella valenciana?"],
                    ],
                    inputs=question_input,
                    label="Preguntas de ejemplo",
                )

                with gr.Accordion("Fuentes y fragmentos citados", open=True):
                    sources_output = gr.Markdown(
                        value="_Haz una pregunta para ver los fragmentos recuperados._",
                        elem_classes=["sources-box"],
                    )

        if not public_demo:
            upload_btn.click(
                fn=handle_upload,
                inputs=[file_input],
                outputs=[status_md],
            )
            samples_btn.click(
                fn=handle_load_samples,
                inputs=[],
                outputs=[status_md],
            )
            clear_kb_btn.click(
                fn=handle_clear_kb,
                inputs=[],
                outputs=[status_md, chatbot, sources_output],
            )
        send_btn.click(
            fn=handle_chat,
            inputs=[question_input, chatbot],
            outputs=[question_input, chatbot, sources_output],
        )
        question_input.submit(
            fn=handle_chat,
            inputs=[question_input, chatbot],
            outputs=[question_input, chatbot, sources_output],
        )
        clear_chat_btn.click(
            fn=handle_clear_chat,
            inputs=[],
            outputs=[chatbot, sources_output],
        )

    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )
