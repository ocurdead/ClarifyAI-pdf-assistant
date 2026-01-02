# Clarify

Clarify is a small Retrieval-Augmented Generation (RAG) application for exploring and conversing with PDF documents. It uses embeddings, a vector store (FAISS), and an LLM to provide context-aware answers via a Streamlit interface.

## Features

- Upload and process PDF documents
- Build and persist a FAISS vector index
- Perform semantic search over documents
- Chat / ask questions grounded in your uploaded PDFs
- Simple Streamlit UI for interactive use

## Quickstart

Prerequisites:

- Python 3.10+
- pip

Create a virtual environment, install dependencies, then run the app:

```bash
python -m venv .venv
.\.venv\Scripts\activate    # Windows
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the URL printed by Streamlit (usually http://localhost:8501).

## Project structure

- `streamlit_app.py` — Streamlit frontend and user interface
- `main.py` — Application entry / orchestration (if present)
- `rag_pipeline.py` — RAG pipeline orchestration
- `vector_store.py` — FAISS index management and persistence
- `embedding_service.py` — Embedding creation/wrappers
- `llm_service.py` — LLM query / completion wrappers
- `pdf_processor.py` — PDF parsing and chunking utilities
- `models.py` — Data models and schemas
- `config.py` — Configuration values and constants
- `data/` — Persistent data directory
  - `faiss_index` — persisted FAISS index files
  - `metadata.json` — metadata for indexed documents
  - `uploads/` — uploaded PDFs

## Usage

1. Run the Streamlit app.
2. Use the UI to upload PDFs or point to existing files in `data/uploads/`.
3. The app will process PDFs, create embeddings, and update the FAISS index.
4. Ask questions in the chat/search box — responses are grounded in the indexed documents.

## Configuration

Edit `config.py` to change settings such as embedding model, LLM settings, or data paths.

## Data persistence

The vector index and metadata are stored under `data/` so you can retain state between runs. Back up `data/faiss_index` and `data/metadata.json` if needed.

## Development

- Code is organized into modular services (`embedding_service`, `llm_service`, `vector_store`).
- Add new model integrations by implementing the appropriate service wrapper.

## Contributing

Contributions are welcome. Open an issue or submit a PR. Please include tests for new functionality when practical.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

