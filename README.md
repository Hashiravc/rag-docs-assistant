---
title: "Cómo construí una app RAG con Python, Groq y Hugging Face Spaces (con CI/CD)"
published: true
description: "Guía paso a paso para crear, probar y desplegar una aplicación RAG de forma automatizada."
tags: rag, python, ai, devops
cover_image: "https://raw.githubusercontent.com/Hashiravc/rag-docs-assistant/main/docs/img/cover.png"
---

[![CI/CD - Test and Deploy to HF Spaces](https://github.com/Hashiravc/rag-docs-assistant/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Hashiravc/rag-docs-assistant/actions/workflows/ci-cd.yml)

# rag-docs-assistant: Asistente de documentos con RAG, Groq y despliegue automatizado

## 1. Introducción: qué es RAG y por qué sirve

Cuando conectamos un modelo de lenguaje grande (LLM) directamente a un chat empresarial o técnico, aparecen dos obstáculos inmediatos: **las alucinaciones** y **el acceso a datos privados**. Un modelo generalista no conoce el manual interno de soporte de tu equipo, tus PDFs de políticas ni la documentación que actualizaste ayer. Y cuando no sabe algo, suele rellenar el vacío con respuestas convincentes pero falsas.

**Retrieval-Augmented Generation (RAG)** resuelve este problema sin necesidad de reentrenar ni hacer *fine-tuning* del modelo. En lugar de pedirle al LLM que confíe únicamente en su memoria paramétrica, el sistema recupera primero los fragmentos más relevantes de nuestros documentos y los inserta como contexto verificable dentro del prompt. Además, si la información no aparece en esos fragmentos, instruimos explícitamente al modelo para que responda `"No encontré eso en los documentos"` y cite siempre las fuentes utilizadas.

En este artículo te muestro cómo diseñé, probé y desplegué **rag-docs-assistant**: una aplicación web en Python capaz de indexar archivos PDF, TXT y Markdown, responder preguntas en español y desplegarse automáticamente en Hugging Face Spaces tras pasar la suite de pruebas en GitHub Actions.

---

## 2. Arquitectura del sistema

El flujo completo se divide en dos fases: **indexación** (ingesta y vectorización) y **consulta** (recuperación y generación con citas):

```mermaid
flowchart LR
    A["Documentos (PDF, TXT, MD)"] --> B["Ingesta (pypdf / texto)"]
    B --> C["Chunking (800 chars / overlap 120)"]
    C --> D["Embeddings (multilingual-e5-small)"]
    D --> E["Vector DB (ChromaDB)"]
    Q["Pregunta del usuario"] --> D2["Embedding de consulta"]
    D2 --> F["Retriever (Top-K = 4)"]
    E --> F
    F --> G["Prompt con contexto estricto"]
    G --> H["LLM Groq (llama-3.1-8b-instant)"]
    H --> I["Respuesta + Fuentes citadas"]
```

---

## 3. Stack tecnológico y por qué lo elegí

Elegí cada pieza buscando simplicidad, latencia baja en CPU/API y cero costos de infraestructura para la demo:

- **Gradio (`6.33.0`):** permite construir la interfaz de carga de archivos, chat y panel de citas en un solo archivo Python (`app.py`), con soporte nativo en Hugging Face Spaces.
- **LangChain Text Splitters (`1.2.0`) + `pypdf`:** extraen texto página a página y segmentan con `RecursiveCharacterTextSplitter` respetando párrafos y oraciones antes de cortar por longitud.
- **`intfloat/multilingual-e5-small` (`sentence-transformers`):** modelo ligero (384 dimensiones) con excelente desempeño en español, ejecutable en CPU dentro de un Space gratuito.
- **ChromaDB (`1.5.9`):** base vectorial embebida que funciona tanto en memoria (`EphemeralClient`) como en disco (`PersistentClient`), ideal para no depender de servicios externos.
- **Groq API (`llama-3.1-8b-instant`):** ofrece inferencia ultrarrápida y capa gratuita generosa sin necesidad de GPU propia.
- **Pytest + GitHub Actions:** garantizan que cada `push` a `main` valide la lógica antes de publicar en producción.

---

## 4. Implementación paso a paso

El proyecto organiza cada responsabilidad en módulos independientes dentro de `src/`:

### Ingesta y chunking (`src/ingest.py`)

Extraemos el texto preservando el número de página en los PDFs y aplicamos `RecursiveCharacterTextSplitter` con `chunk_size=800` y `chunk_overlap=120` para no perder contexto entre bloques consecutivos:

```python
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
```

### Embeddings semánticos (`src/embeddings.py`)

Los modelos de la familia E5 requieren prefijos distintos para documentos (`passage: `) y preguntas (`query: `), además de normalización L2 para comparar mediante similitud coseno:

```python
class EmbeddingModel:
    """Wrapper sobre `SentenceTransformer` con soporte para prefijos de modelos E5."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._is_e5 = "e5" in model_name.lower()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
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
        prepared = f"query: {query}" if self._is_e5 else query
        vector = self._get_model().encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
```

### Vector Store (`src/vectorstore.py`)

`VectorStore` encapsula ChromaDB usando `hnsw:space: cosine`. Al indexar con `upsert`, evitamos errores si el usuario vuelve a subir el mismo documento:

```python
    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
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
        # Convertimos distancia coseno en similitud en [0, 1]
```

### Cadena RAG (`src/rag.py`)

Antes de llamar a Groq, recuperamos los `top_k=4` fragmentos más cercanos. Si la base está vacía o ningún fragmento supera el umbral, ni siquiera invocamos al LLM:

```python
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
```

### Interfaz Gradio (`app.py`) y configuración (`src/config.py`)

Toda la parametrización (`GROQ_API_KEY`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` y `CHROMA_PERSIST_DIR`) se centraliza en `src/config.py` mediante `Settings` y `python-dotenv`, evitando valores mágicos o credenciales en el código fuente.

Al iniciar la aplicación en `app.py`, `create_demo` indexa automáticamente los tres documentos de ejemplo ubicados en `data/` (`guia_rag_arquitectura.md`, `manual_soporte_acme.txt` y `politicas_internas_acme.pdf`) para que la demo funcione desde el primer segundo. Además, permite subir archivos adicionales, limpiar la base vectorial y mostrar debajo del chat cada fragmento recuperado con su archivo, página y puntaje de similitud:

```python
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
```

### Cómo ejecutarlo localmente

```bash
git clone https://github.com/Hashiravc/rag-docs-assistant.git
cd rag-docs-assistant
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # Añade tu GROQ_API_KEY
python app.py
```

---

## 5. Pruebas con pytest

En `tests/` cubrimos tres áreas críticas sin depender de llamadas externas ni descargas pesadas en CI:

1. **`tests/test_ingest.py`:** valida `chunk_size=800`, `chunk_overlap=120`, extracción multipágina de PDFs y manejo de formatos no soportados.
2. **`tests/test_vectorstore.py`:** utiliza un proveedor de embeddings determinista (`DeterministicKeywordEmbeddings`) para verificar que ChromaDB recupere primero el fragmento correcto.
3. **`tests/test_rag.py`:** mockea el cliente de Groq para comprobar que `RAGPipeline.ask()` devuelve `"No encontré eso en los documentos"` cuando no hay contexto y que construye correctamente el prompt y las fuentes cuando sí hay evidencia.

---

## 6. Despliegue automatizado (CI/CD)

El archivo `.github/workflows/ci-cd.yml` define dos jobs encadenados en cada `push` a `main`:

1. **`test`:** instala las dependencias de `requirements.txt` y ejecuta `pytest -v`.
2. **`deploy` (`needs: test`):** solo corre si las pruebas pasan. Ejecuta `python deploy/prepare_space.py --output space_dist` para copiar el código de ejecución junto al `README.md` con metadatos de Gradio y sube el paquete resultante a Hugging Face Spaces mediante `HfApi.upload_folder`.

### Secrets necesarios

Para que el pipeline y la demo funcionen de forma segura sin exponer credenciales:

- **En GitHub** (*Settings → Secrets and variables → Actions*): añade `HF_TOKEN` (token de Hugging Face con permiso de escritura).
- **En Hugging Face Space** (*Settings → Variables and secrets → Repository secrets*): añade `GROQ_API_KEY` con tu clave de Groq.

---

## 7. Demo en vivo

Puedes probar el asistente directamente en Hugging Face Spaces:

- **Space en vivo:** [https://huggingface.co/spaces/Hashiravc/rag-docs-assistant](https://huggingface.co/spaces/Hashiravc/rag-docs-assistant)

Espacio reservado para las capturas de la aplicación en funcionamiento:

![Pantalla principal de rag-docs-assistant con documentos de ejemplo](docs/img/app-home.png)

![Respuesta generada con fragmentos y fuentes citadas](docs/img/rag-sources.png)

---

## 8. Problemas encontrados y cómo los resolví

1. **Conflicto entre front matter de Dev.to y Hugging Face Spaces:** tanto Dev.to como HF Spaces exigen un bloque YAML al inicio de `README.md`, pero con campos incompatibles. Lo resolví manteniendo el artículo de Dev.to en la raíz y creando `deploy/prepare_space.py`, que genera un `README.md` específico con `sdk: gradio` y `app_file: app.py` dentro de `space_dist/` durante el despliegue.
2. **Cambios de API en Gradio 6:** en `gradio==6.33.0`, el parámetro `type` desapareció de `gr.Chatbot` y propiedades como `theme` y `css` pasaron de `gr.Blocks()` a `demo.launch()`. Ajustar esos puntos evitó errores `TypeError` al arrancar.
3. **Pruebas rápidas en CI sin descargar modelos de 470 MB:** al definir un `Protocol` (`EmbeddingProvider`), los tests de `VectorStore` inyectan un embedder determinista en memoria y completan en pocos segundos.

---

## 9. Costos, límites y mejoras futuras

Con el stack actual, el costo monetario para una demo es **$0**: Groq ofrece acceso gratuito con límites por minuto y Hugging Face Spaces provee CPU básica gratuita (`cpu-basic`, 16 GB RAM). El límite principal es la persistencia efímera del almacenamiento en Spaces gratuitos y la ausencia de historial conversacional multi-turno en la búsqueda vectorial.

Como siguientes pasos para llevarlo a producción:
- Añadir **reranking** (por ejemplo con un *cross-encoder* ligero) tras recuperar `top_k=10` candidatos.
- Integrar **evaluación automática con RAGAS** para medir fidelidad (*faithfulness*) y relevancia del contexto.
- Incorporar **memoria de chat** con reformulación de preguntas (*query condensation*) para soportar repreguntas contextuales.

---

## 10. Conclusiones y links

Construir un flujo RAG confiable depende tanto del prompting estricto y la calidad del *chunking* como de automatizar pruebas y despliegues desde el primer día. Con menos de 400 líneas de código modular en Python ya cuentas con una base sólida, verificable y lista para extender.

- **Repositorio en GitHub:** [https://github.com/Hashiravc/rag-docs-assistant](https://github.com/Hashiravc/rag-docs-assistant)
- **Demo en Hugging Face Spaces:** [https://huggingface.co/spaces/Hashiravc/rag-docs-assistant](https://huggingface.co/spaces/Hashiravc/rag-docs-assistant)
- **Documentación consultada:** [Gradio Docs](https://www.gradio.app/docs), [ChromaDB Docs](https://docs.trychroma.com/), [Groq API Docs](https://console.groq.com/docs/overview) y [Hugging Face Hub Python SDK](https://huggingface.co/docs/huggingface_hub/index).
