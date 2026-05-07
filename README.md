# rag-langchain-openai-sample

A minimal **Retrieval-Augmented Generation (RAG)** pipeline written in Python using:

- [LangChain](https://python.langchain.com/) for the RAG orchestration
- [FAISS](https://github.com/facebookresearch/faiss) as a local in-memory vector store
- [OpenAI](https://platform.openai.com/) for the embedding model (`text-embedding-3-small`) and the chat model (`gpt-4o-mini`)

This repository is intentionally tiny — it is a *sample* meant to illustrate the moving parts of a RAG system, not a production-ready setup.

## Pipeline overview

```
docs/  ──►  TextLoader  ──►  RecursiveCharacterTextSplitter  ──►  OpenAIEmbeddings  ──►  FAISS index
                                                                                              │
                                                                user query ──►  retriever  ◄──┘
                                                                                  │
                                                                                  ▼
                                                                          ChatOpenAI (LLM)
                                                                                  │
                                                                                  ▼
                                                                              answer
```

## Project layout

```
.
├── data/                       # Tiny sample corpus the pipeline indexes
│   ├── langchain.txt
│   ├── faiss.txt
│   └── rag.txt
├── src/
│   ├── ingest.py               # Load docs, split, embed, build FAISS index
│   ├── query.py                # One-shot question → answer
│   └── rag_pipeline.py         # Reusable build_rag_chain() helper
├── .env.example                # Copy to .env and add your OpenAI key
├── requirements.txt
└── README.md
```

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set your OpenAI API key

```bash
cp .env.example .env
# edit .env and paste your key in OPENAI_API_KEY=...
```

### 3. Build the FAISS index

```bash
python src/ingest.py
```

This reads everything under `data/`, splits each document into chunks, embeds them with `text-embedding-3-small`, and writes a local FAISS index to `./faiss_index/`.

### 4. Ask a question

```bash
python src/query.py "What is RAG?"
```

Example output:

```
Q: What is RAG?
A: Retrieval-Augmented Generation (RAG) is a technique that combines a
   retriever over an external knowledge base with a generative language
   model, so the model can ground its answers in source documents...
Sources:
  - data/rag.txt
  - data/langchain.txt
```

## Notes

- The OpenAI key is read from the `OPENAI_API_KEY` environment variable. `python-dotenv` automatically loads `.env` if present.
- The FAISS index is persisted to `./faiss_index/` so you do not have to re-embed on every query.
- Swap the embedding model by changing `EMBED_MODEL` in `src/rag_pipeline.py`.
- This sample is for learning purposes — for production you'd want chunk metadata, citations, evals, retries, async, etc.
