"""Reusable helpers for building the RAG pipeline.

This module wires together:
  - OpenAIEmbeddings (text-embedding-3-small) for vectorizing chunks
  - FAISS as a local in-memory vector store
  - ChatOpenAI (gpt-4o-mini) as the generator
  - A simple LCEL chain: retriever | prompt | llm | parser

It is intentionally small so the moving parts of a RAG system are easy to read.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
INDEX_DIR = REPO_ROOT / "faiss_index"

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer the user's question using ONLY "
            "the provided context. If the answer is not in the context, say you "
            "don't know. Keep answers concise.",
        ),
        (
            "human",
            "Question: {question}\n\nContext:\n{context}\n\nAnswer:",
        ),
    ]
)


def _require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export OPENAI_API_KEY in your shell."
        )


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """Load every .txt file under data_dir as a LangChain Document."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    docs: list[Document] = []
    for path in sorted(data_dir.glob("*.txt")):
        loader = TextLoader(str(path), encoding="utf-8")
        docs.extend(loader.load())
    if not docs:
        raise RuntimeError(f"No .txt files found in {data_dir}")
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def build_embeddings() -> OpenAIEmbeddings:
    _require_api_key()
    return OpenAIEmbeddings(model=EMBED_MODEL)


def build_vectorstore(chunks: list[Document]) -> FAISS:
    """Embed chunks and return an in-memory FAISS index."""
    embeddings = build_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def save_vectorstore(vectorstore: FAISS, path: Path = INDEX_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(path))


def load_vectorstore(path: Path = INDEX_DIR) -> FAISS:
    embeddings = build_embeddings()
    return FAISS.load_local(
        str(path),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def format_docs(docs: list[Document]) -> str:
    """Stitch retrieved documents into a single context string."""
    return "\n\n".join(
        f"[{i + 1}] {doc.page_content}" for i, doc in enumerate(docs)
    )


def build_rag_chain(vectorstore: FAISS):
    """Return an LCEL chain: question -> answer string."""
    _require_api_key()
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
