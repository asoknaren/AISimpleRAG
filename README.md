# AISimpleRAG

Simple QA RAG service built with FastAPI, PostgreSQL + pgvector, and pluggable local/OpenAI inference.

## Features

- CRUD operations for QA pairs.
- Semantic search with cosine similarity thresholding.
- Top-k retrieval (default 5 matches).
- Retrieval-augmented answer generation via local (`sentence-transformers` + Ollama) or OpenAI mode.
- Test suite for CRUD, retrieval constraints, embedding regeneration, and RAG response shape.

## Prerequisites

- Python 3.10+
- `uv`
- PostgreSQL 14+ with `pgvector` extension available
- For local mode: Ollama running locally (default: `http://localhost:11434`)
- For OpenAI mode: valid OpenAI API key and network access to configured endpoint

## Quick Start

1. Install dependencies:

```powershell
uv sync
```

2. Create a `.env` file (or copy from `.env.example`) and adjust values as needed.

3. Ensure PostgreSQL is available and has `pgvector` support.
CREATE EXTENSION IF NOT EXISTS vector;

using postgreSQL 17 version for testing

or use docker - 
docker run --name simplerag-db -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD='postgres$#$' -e POSTGRES_DB=aisimpleragtest -p 5434:5432 -v simplerag_data:/var/lib/postgresql/data -d pgvector/pgvector:pg17

If you use the Docker command above, set matching values in `.env`:

```env
POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5434
POSTGRES_DB=aisimpleragtest
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres$#$
```

4. Start Ollama and pull a model if needed:

```powershell
ollama pull llama3.1:8b
```

5. Run the API:

```powershell
uv run python main.py
```

API default URL: `http://localhost:8765`

For a request-by-request walkthrough of listing, creating, fetching, searching, and generating answers, see the [Code Flow Guide](docs/code-flow.md).

## Environment Variables

The application is configured via environment variables (also documented in `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `AI_PROVIDER` | `local` | Inference provider (`local` uses sentence-transformers + Ollama, `openai` uses OpenAI for embeddings and generation) |
| `VECTOR_DB_BACKEND` | `postgresql` | Active vector database implementation (`postgresql` or `chromadb`) |
| `CHROMA_PERSIST_DIRECTORY` | `.chroma` | Local persistence directory used when `VECTOR_DB_BACKEND=chromadb` |
| `CHROMA_COLLECTION_NAME` | `qa_records` | ChromaDB collection name used for QA records |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Local sentence-transformer model used when `AI_PROVIDER=local` |
| `EMBEDDING_DIMENSION` | `384` | Vector dimension stored in pgvector |
| `SEARCH_MIN_SCORE` | `0.45` | Minimum cosine similarity score for search results |
| `SEARCH_TOP_K` | `5` | Maximum number of retrieved matches |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server base URL used when `AI_PROVIDER=local` |
| `OLLAMA_MODEL_NAME` | `llama3.1:8b` | Ollama model used for generation when `AI_PROVIDER=local` |
| `OLLAMA_TIMEOUT_SECONDS` | `30.0` | HTTP timeout for Ollama requests when `AI_PROVIDER=local` |
| `OPENAI_API_KEY` | `` | API key used when `AI_PROVIDER=openai` |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model used when `AI_PROVIDER=openai` |
| `OPENAI_GENERATION_MODEL` | `gpt-4o-mini` | Chat/completion model used when `AI_PROVIDER=openai` |
| `OPENAI_TIMEOUT_SECONDS` | `30.0` | HTTP timeout for OpenAI requests |
| `OPENAI_MAX_TOKENS` | `400` | Maximum output tokens requested from OpenAI chat completions |
| `POSTGRES_HOST` | `127.0.0.1` | PostgreSQL host |
| `POSTGRES_PORT` | `5432` | PostgreSQL port |
| `POSTGRES_DB` | `aisimplerag` | Database name |
| `POSTGRES_USER` | `postgres` | Database user |
| `POSTGRES_PASSWORD` | `postgres` | Database password |
| `POSTGRES_SCHEMA` | `public` | Schema for QA table |

## API Endpoints

- `GET /health`
- `POST /qa`
- `PUT /qa/{qa_id}`
- `DELETE /qa/{qa_id}`
- `GET /qa/{qa_id}`
- `GET /qa`
- `POST /qa/search`
- `POST /qa/rag`

## Testing

Run all tests:

```powershell
uv run pytest -q
```

## Notes

- On startup, the app attempts to create the `vector` extension (`CREATE EXTENSION IF NOT EXISTS vector`) and creates schema/tables if missing.
- If the configured generator is unavailable (Ollama or OpenAI), the RAG service returns a deterministic fallback answer based on retrieved context.
- `EMBEDDING_DIMENSION` must match the embedding size written to pgvector. In OpenAI mode with `text-embedding-3-*` models, the app requests this exact dimension from OpenAI so local and OpenAI providers can share one vector schema.


## Test questions you can ask for this topic:
Input Question: how a normalized vector maintains a same meaning as a full vector ?

- What is the difference between a normalized vector and a full vector?
- Why is vector normalization used in semantic search?
- Does normalization change the meaning of an embedding or only its scale?
- How does cosine similarity relate to normalized vectors?
- What information is lost when a vector is normalized?
- Can two vectors with different lengths become identical after normalization?
- Why is direction more important than magnitude in embedding comparison?
- When would normalization be a bad idea?
- How do normalized vectors help compare text meaning?
- What does it mean if two normalized vectors have a cosine similarity near 1?
- What does it mean if two normalized vectors have a cosine similarity near 0?
- How would normalization affect retrieval in a vector database?