# Code Flow Guide

This guide follows the main API requests from validation through service logic to the configured vector store. It is intended as a code-reading map; for installation and environment variables, start with the [README](../README.md).

## Architecture at a Glance

```mermaid
flowchart LR
	Client["Client"] --> API["FastAPI API"]
	API --> Services["Application services\nCRUD, search, RAG"]
	Services --> Store["QAStore abstraction"]
	Store --> PostgreSQL["PostgreSQL + pgvector"]
	Store --> Chroma["ChromaDB"]
	Services --> AI["AI providers\nEmbeddings and generation"]
	AI --> Local["Sentence Transformers / Ollama"]
	AI --> OpenAI["OpenAI"]
	PostgreSQL --> Response["API response"]
	Chroma --> Response
	Local --> Response
	OpenAI --> Response
	Response --> Client
```

`VECTOR_DB_BACKEND` selects the store, and `AI_PROVIDER` selects the AI integrations. Search and RAG share retrieval; RAG also generates an answer from the retrieved context.

## Start Here

Read these files in order:

1. [`main.py`](../main.py): imports the FastAPI app and starts Uvicorn.
2. [`aisimplerag/app.py`](../aisimplerag/app.py): creates the app, registers routes, and initializes storage at startup.
3. [`aisimplerag/core/config.py`](../aisimplerag/core/config.py): loads settings such as the AI provider, vector-store backend, search threshold, and top-k limit.
4. [`aisimplerag/api/schemas.py`](../aisimplerag/api/schemas.py): defines request validation and response shapes.
5. [`aisimplerag/api/router.py`](../aisimplerag/api/router.py): connects HTTP endpoints to repositories and services.
6. [`aisimplerag/db/store.py`](../aisimplerag/db/store.py): defines the `QAStore` interface and PostgreSQL/ChromaDB implementations.

At startup, `app.py` calls `init_db()`. `db/session.py` calls the cached `get_store()` factory, which selects a store using `VECTOR_DB_BACKEND`, then initializes it. The API dependency `get_db()` yields that selected store to request handlers.

## Listing QA Records

Request: `GET /qa?limit=100&offset=0`

1. `list_qa_endpoint` in `api/router.py` accepts and bounds `limit` and `offset`.
2. The router calls `list_qa` in `db/repositories/qa_repository.py`.
3. The repository delegates to the active store's `list_qa` implementation.
4. The router validates each returned record as `QAResponse` and returns a list. This response does not include the embedding.

PostgreSQL orders records by ID before paging. ChromaDB reads records, sorts them by ID, then applies the offset and limit.

## Creating a QA Record

Request: `POST /qa` with `question` and `answer`.

1. FastAPI validates the body as `QACreateRequest`.
2. `create_qa_endpoint` asks `services/embedding.py` to embed the question. The answer is stored as text and is not embedded.
3. The embedding service chooses OpenAI when `AI_PROVIDER=openai`; otherwise it uses the configured Sentence Transformers model. It checks that the vector dimension matches `EMBEDDING_DIMENSION`.
4. The router calls `create_qa` in the repository, which delegates to the selected store.
5. The store persists the question, answer, and embedding. The router returns a `QAResponse` with HTTP 201.

## Getting a QA Record by ID

Request: `GET /qa/{qa_id}`.

1. `get_qa_endpoint` asks the repository for the record with that ID.
2. The repository delegates to the active store's `get_qa_by_id` method.
3. If there is no record, the endpoint returns HTTP 404. Otherwise it returns `QADetailResponse`, which includes the question embedding as well as the regular QA fields.

## Semantic QA Search

Request: `POST /qa/search` with a question.

1. FastAPI validates the body as `SearchRequest`.
2. `search_questions_endpoint` calls `retrieve_matches` in `services/retrieval.py`.
3. Retrieval embeds the incoming question and reads the minimum score and maximum result count from settings (`SEARCH_MIN_SCORE` and `SEARCH_TOP_K`).
4. `search_similar_questions` in the repository delegates the vector comparison to the active store. PostgreSQL uses pgvector cosine distance; ChromaDB queries its cosine collection. Both convert distance to a similarity score, filter below the threshold, and cap results at top-k.
5. The router returns each matched QA record with its similarity score in a `SearchMatch`.

## RAG Search and Answer

Request: `POST /qa/rag` with a question.

1. `rag_answer_endpoint` calls `build_rag_response` in `services/rag.py`.
2. RAG calls the same `retrieve_matches` flow used by semantic QA search.
3. `_build_prompt` combines the question and retrieved QA context.
4. The configured generator is called: Ollama for local mode or OpenAI when `AI_PROVIDER=openai`.
5. If generation raises an exception, RAG returns a deterministic fallback based on the closest retrieved QA, or a no-context message when there are no matches.
6. The API response contains the original question, generated answer, and the matched QA records with similarity scores.

## Useful Tests to Read

- [`tests/test_api_crud.py`](../tests/test_api_crud.py): endpoint behavior for create, update, delete, get, and list.
- [`tests/test_retrieval_behavior.py`](../tests/test_retrieval_behavior.py): embedding, threshold, and top-k handoff in retrieval.
- [`tests/test_rag_response.py`](../tests/test_rag_response.py): generated response shape and fallback behavior.
- [`tests/test_vector_store_backend.py`](../tests/test_vector_store_backend.py): backend selection and ChromaDB CRUD/search behavior.

## A Note About the Store Dependency

The API router's dependency is named `db`, but `get_db()` yields a `QAStore` selected by `VECTOR_DB_BACKEND`. The router currently annotates this parameter as a SQLAlchemy `Session`; when tracing actual runtime behavior, follow `get_db()` and the `QAStore` protocol in `db/store.py`.