"""Build the FAISS index from documents in ./data and save it to ./faiss_index.

Run once after editing the corpus:

    python src/ingest.py
"""

from __future__ import annotations

from rag_pipeline import (
    INDEX_DIR,
    build_vectorstore,
    load_documents,
    save_vectorstore,
    split_documents,
)


def main() -> None:
    print("Loading documents from ./data ...")
    docs = load_documents()
    print(f"  Loaded {len(docs)} document(s).")

    print("Splitting into chunks ...")
    chunks = split_documents(docs)
    print(f"  Produced {len(chunks)} chunk(s).")

    print("Embedding chunks with OpenAI and building FAISS index ...")
    vectorstore = build_vectorstore(chunks)

    save_vectorstore(vectorstore)
    print(f"Saved FAISS index to {INDEX_DIR}")


if __name__ == "__main__":
    main()
