"""Ask the RAG pipeline a question.

Usage:
    python src/query.py "What is RAG?"

If you don't pass a question on the command line you'll be prompted for one.
"""

from __future__ import annotations

import sys

from rag_pipeline import (
    INDEX_DIR,
    TOP_K,
    build_rag_chain,
    load_vectorstore,
)


def main() -> None:
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:]).strip()
    else:
        question = input("Question: ").strip()

    if not question:
        print("No question provided.")
        sys.exit(1)

    if not INDEX_DIR.exists():
        print(
            f"FAISS index not found at {INDEX_DIR}. Run `python src/ingest.py` first."
        )
        sys.exit(1)

    vectorstore = load_vectorstore()
    chain = build_rag_chain(vectorstore)

    answer = chain.invoke(question)

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    sources = retriever.invoke(question)

    print(f"\nQ: {question}")
    print(f"A: {answer}\n")
    print("Sources:")
    seen: set[str] = set()
    for doc in sources:
        src = doc.metadata.get("source", "<unknown>")
        if src not in seen:
            print(f"  - {src}")
            seen.add(src)


if __name__ == "__main__":
    main()
