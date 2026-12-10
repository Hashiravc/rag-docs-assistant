[![Pruebas en GitHub Actions](https://github.com/Hashiravc/rag-docs-assistant/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Hashiravc/rag-docs-assistant/actions/workflows/ci-cd.yml)

# rag-docs-assistant: Asistente de documentos con RAG, Groq y despliegue automatizado

## 1. Introducción: qué es RAG y por qué sirve

Cuando conectamos un modelo de lenguaje grande (LLM) directamente a un chat empresarial o técnico, aparecen dos obstáculos inmediatos: **las alucinaciones** y **el acceso a datos privados**. Un modelo generalista no conoce el manual interno de soporte de tu equipo, tus PDFs de políticas ni la documentación que actualizaste ayer. Y cuando no sabe algo, suele rellenar el vacío con respuestas convincentes pero falsas.

**Retrieval-Augmented Generation (RAG)** resuelve este problema sin necesidad de reentrenar ni hacer *fine-tuning* del modelo. En lugar de pedirle al LLM que confíe únicamente en su memoria paramétrica, el sistema recupera primero los fragmentos más relevantes de nuestros documentos y los inserta como contexto verificable dentro del prompt. Además, si la información no aparece en esos fragmentos, instruimos explícitamente al modelo para que responda `"No encontré eso en los documentos"` y cite siempre las fuentes utilizadas.

En este artículo te muestro cómo diseñé, probé y desplegué **rag-docs-assistant**: una aplicación web en Python capaz de indexar archivos PDF, TXT y Markdown, responder preguntas en español con citas. GitHub Actions ejecuta las pruebas y la demo pública corre en Render.

---

## 2. Arquitectura del sistema

El flujo completo se divide en dos fases: **indexación** (ingesta y vectorización) y **consulta** (recuperación y generación con citas):

```mermaid
flowchart LR
    A["Documentos (PDF, TXT, MD)"] --> B["Ingesta (pypdf / texto)"]
    B --> C["Chunking (800 chars / overlap 120)"]
    C --> D["Embeddings semánticos o léxicos"]
    D --> E["Vector DB (ChromaDB)"]
    Q["Pregunta del usuario"] --> D2["Embedding de consulta"]
    D2 --> F["Retriever (Top-K = 4)"]
    E --> F
    F --> G["Prompt con contexto estricto"]
    G --> H["Groq (openai/gpt-oss-20b)"]
    H --> I["Respuesta + Fuentes citadas"]
```

---

## 3. Stack tecnológico y por qué lo elegí

Elegí cada pieza buscando simplicidad, latencia baja en CPU/API y cero costos de infraestructura para la demo:

- **Gradio (`6.33.0`):** permite construir la interfaz de carga de archivos, chat y panel de citas en un solo archivo Python (`app.py`).
- **LangChain Text Splitters (`1.2.0`) + `pypdf`:** extraen texto página a página y segmentan con `RecursiveCharacterTextSplitter` respetando párrafos y oraciones antes de cortar por longitud.
- **`intfloat/multilingual-e5-small` (`sentence-transformers`):** modelo multilingüe de 384 dimensiones usado para la búsqueda semántica local.
- **ChromaDB (`1.5.9`):** base vectorial embebida que funciona tanto en memoria (`EphemeralClient`) como en disco (`PersistentClient`), ideal para no depender de servicios externos.
- **Groq API (`openai/gpt-oss-20b`):** genera las respuestas en español usando los fragmentos recuperados.
- **Pytest + GitHub Actions:** ejecutan la suite de pruebas en cada cambio a `main`.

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

La demo pública usa `EMBEDDING_MODEL=lexical-hash`. Cada palabra se asigna de forma determinista a una posición en un vector de 4096 dimensiones. Esto evita cargar SentenceTransformers y PyTorch en Render. La búsqueda léxica depende de las palabras compartidas y puede perder coincidencias cuando la pregunta usa sinónimos.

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

Al iniciar la aplicación en `app.py`, `create_demo` indexa automáticamente los tres documentos de ejemplo ubicados en `data/` (`guia_rag_arquitectura.md`, `manual_soporte_acme.txt` y `politicas_internas_acme.pdf`) para que la demo funcione desde el primer segundo. En local se pueden subir archivos y limpiar la base. La demo pública habilita `PUBLIC_DEMO=1` y permite consultar los ejemplos precargados. Ambas modalidades muestran los fragmentos recuperados con su archivo, página y puntaje de similitud:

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
cp .env.example .env       # Edita GROQ_API_KEY y establece GROQ_MODEL=openai/gpt-oss-20b
python app.py
```

---

## 5. Pruebas con pytest

En `tests/` cubrimos tres áreas críticas sin depender de llamadas externas ni descargas pesadas en CI:

1. **`tests/test_ingest.py`:** valida `chunk_size=800`, `chunk_overlap=120`, extracción multipágina de PDFs y manejo de formatos no soportados.
2. **`tests/test_vectorstore.py`:** utiliza un proveedor de embeddings determinista (`DeterministicKeywordEmbeddings`) para verificar que ChromaDB recupere primero el fragmento correcto.
3. **`tests/test_rag.py`:** mockea el cliente de Groq para comprobar que `RAGPipeline.ask()` devuelve `"No encontré eso en los documentos"` cuando no hay contexto y que construye correctamente el prompt y las fuentes cuando sí hay evidencia.

---

## 6. Despliegue en Render

Creé un servicio web de Python en el plan Free usando un Blueprint definido en `render.yaml`. Render usa Python 3.11, instala `deploy/requirements-render.txt` y arranca la aplicación con `python app.py`. Gradio escucha en `0.0.0.0` y toma el puerto de la variable `PORT`.

En **Environment** de Render configuré `GROQ_API_KEY` como secreto y `GROQ_MODEL=openai/gpt-oss-20b`. El Blueprint activa la búsqueda léxica y el modo de consulta pública con documentos precargados.

GitHub Actions ejecuta `pytest -v`. El job anterior de Hugging Face queda disponible mediante ejecución manual. El primer despliegue en Render se inició desde el Blueprint y la actualización del modelo desde el panel de Render. El Blueprint declara `autoDeployTrigger: checksPass` para una integración de Git conectada. Con un origen configurado por URL pública, los despliegues del servicio se inician manualmente. [Documentación de despliegues de Render](https://render.com/docs/deploys)

## 7. Prueba en la demo pública

Abrí el [chat en Render](https://rag-docs-assistant-wily.onrender.com) y pregunté **«¿Cuál es el SLA de primera respuesta para Severidad 1?»**. El chat respondió **«máximo 15 minutos»**, citó `manual_soporte_acme.txt`, página 1, y mostró el fragmento correspondiente en el panel de fuentes. En esa prueba la app indexó nueve fragmentos de tres documentos.

## 8. Problemas que encontré durante el despliegue

- **Hugging Face devolvió HTTP 402.** El plan de mi cuenta no permitía crear un Space Gradio con CPU básica. Moví la demo a Render.
- **El modelo de Groq devolvió HTTP 404.** Groq retiró `llama-3.1-8b-instant` del plan gratuito. Configuré `openai/gpt-oss-20b`, redeplegué y comprobé la respuesta con cita. [Modelos retirados de Groq](https://console.groq.com/docs/deprecations)
- **SonarCloud recibió un informe duplicado.** El panel mostró que ya había procesado un informe para el mismo commit. La puerta de calidad figuró como aprobada y GitHub Actions registró las pruebas como exitosas. [Ejecución de GitHub Actions](https://github.com/Hashiravc/rag-docs-assistant/actions/runs/48465560452)

## 9. Límites de la demo

La instancia gratuita de Render se suspende tras un periodo de inactividad, por lo que la primera visita puede tardar mientras arranca. La demo consulta los archivos de ejemplo y reconstruye el índice al arrancar. Para probar documentos propios y recuperación semántica, se puede ejecutar la versión local. Cada pregunta se usa como consulta independiente para recuperar contexto. [Plan gratuito de Render](https://render.com/docs/free)

## 10. Enlaces

- [Repositorio en GitHub](https://github.com/Hashiravc/rag-docs-assistant)
- [Chat público en Render](https://rag-docs-assistant-wily.onrender.com)
