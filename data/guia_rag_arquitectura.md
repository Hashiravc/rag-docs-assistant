# Guía de Arquitectura RAG en rag-docs-assistant

## ¿Qué es Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation (RAG) es un patrón de arquitectura que combina un sistema de recuperación semántica de información con un modelo de lenguaje grande (LLM). En lugar de depender exclusivamente de los parámetros entrenados del modelo, el sistema busca fragmentos relevantes dentro de una base documental privada y los inyecta en el prompt antes de generar la respuesta.

Las dos ventajas principales de RAG frente a un LLM aislado son:
1. **Reducción de alucinaciones:** el modelo responde anclado a evidencias verificables.
2. **Actualización sin reentrenamiento:** basta con indexar nuevos archivos PDF, TXT o Markdown para que el asistente conozca la información actualizada.

## Parámetros recomendados de fragmentación (Chunking)

En `rag-docs-assistant` utilizamos `RecursiveCharacterTextSplitter` con:
- **Tamaño de fragmento (`chunk_size`):** 800 caracteres.
- **Solapamiento (`chunk_overlap`):** 120 caracteres (15% del chunk) para evitar cortar ideas o definiciones entre dos bloques consecutivos.
- **Top-K de recuperación:** 4 fragmentos por consulta (`top_k = 4`).

## Embeddings y Base Vectorial

Para texto en español y contenido multilingüe empleamos el modelo `intfloat/multilingual-e5-small` de 384 dimensiones. Los fragmentos se almacenan en **ChromaDB** utilizando distancia coseno (`hnsw:space: cosine`). En los modelos E5, los documentos indexados llevan el prefijo `passage: ` y las preguntas de los usuarios el prefijo `query: `.

## Modelo de Lenguaje (LLM)

La generación de respuestas se realiza mediante la API de **Groq** con el modelo `llama-3.1-8b-instant` y temperatura baja (`0.1`) para priorizar precisión y fidelidad al contexto. Si la información solicitada no aparece en los fragmentos recuperados, el asistente debe responder: `"No encontré eso en los documentos"`.
