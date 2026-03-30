# Secure Offline RAG: Local Critical Knowledge System

Python • Ollama • LangChain • ChromaDB • Streamlit

A compact, 100% offline **Retrieval-Augmented Generation (RAG)** system designed to index critical PDF documents and answer natural language questions using local embeddings and Large Language Models (LLMs). 

Built with a strict focus on **data privacy and security**, this project eliminates any reliance on cloud APIs (like OpenAI or Anthropic), ensuring that highly confidential or sensitive information never leaves the host device. It is fully capable of running in an air-gapped environment.



---

## Key Features & Architecture

* **Absolute Privacy (Air-gapped ready):** All processing—including text extraction, embedding generation, and LLM inference—happens entirely on the local machine.
* ⚡ **Optimized Resource Management:** Implements the *Singleton* design pattern to cache the LLM and Embedding models in memory, drastically reducing latency across multiple queries.
* **Incremental Indexing:** Avoids expensive full re-indexing. If the vector database already exists, new documents are appended incrementally (configurable).
* **Local Vector Persistence:** Efficient on-disk storage using `ChromaDB`.
* **Safe Memory Handling:** Uploaded files are temporarily staged on disk to utilize robust PDF parsers (`PyMuPDF`) and are safely wiped immediately after text extraction.

---

##  Prerequisites

* **Python 3.10+**
# Local Document Question Answering (LangChain + Ollama + Chroma)

Simple, local-first repository that indexes PDF documents into a Chroma
vector store and answers natural-language questions using local Ollama
embeddings and LLMs.

This README explains what the project does, how to download it, install
dependencies, and run the core functionality.

---

## What this project does

- Loads PDF documents, extracts text with PyMuPDF.
- Splits text into chunks suitable for embeddings.
- Computes embeddings using Ollama (local) and persists them in Chroma.
- Provides a RetrievalQA chain (LangChain) wired to the local LLM to answer
  queries over the indexed documents.

The code aims to be efficient for local use by reusing heavy objects (LLM
and embeddings) and avoiding full reindexing unless explicitly requested.

---

## How to download

Clone the repository to your local machine:

```bash
git clone <REPO_URL>
cd sistema_conocimiento_local
```

Replace `<REPO_URL>` with the repository URL (GitHub, GitLab, etc.).

---

## Quick setup

Recommended Python version: 3.10 or newer.

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3. Ensure Ollama is running and has the models you'll use (for example
`nomic-embed-text` and `llama3`). This repo expects local Ollama access.

---

## Run

Two simple ways to run the project (pick one):

- Streamlit UI (recommended for quick testing):

  1. Make sure your venv is active and Ollama is running with required models.
  2. Start the app:

  ```bash
  streamlit run app.py
  ```

- Script (programmatic usage):

  1. Prepare an iterable of file-like objects (e.g. `Streamlit` uploads or a
     list of `pathlib.Path` opened in binary mode).
  2. Minimal example:

  ```python
  from core import procesar_documentos, configurar_qa

  # uploaded_files: iterable of file-like objects
  procesar_documentos(uploaded_files, force_reindex=False)

  qa = configurar_qa()
  if qa is not None:
      print(qa.run("Summarize the main points of the document."))
  else:
      print("Vector DB not found; index documents first.")
  ```

Notes:
- Use `force_reindex=True` only when you need to rebuild the full index.
- `DB_DIR` and `TEMP_DIR` are defined in `core.py`; consider making them
  configurable for deployments.

---

## Troubleshooting

- "Ollama not responding": ensure Ollama is running and the models
  (e.g. `nomic-embed-text`, `llama3`) are available.
- "Chroma DB not found": index documents with `procesar_documentos(...)` or
  run with `force_reindex=True` to build the DB.
- Slow indexing: run indexing as a background/one-off task or increase
  resources/parallelism when safe.

---

