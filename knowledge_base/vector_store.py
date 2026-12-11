"""Chroma vector store: build, load, and rebuild the company knowledge base."""

import logging
import os
import shutil
from collections import Counter
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from knowledge_base.company_data import get_company_documents

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "data/chroma_db")

_embeddings = OpenAIEmbeddings()
logger = logging.getLogger(__name__)


def _split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into smaller chunks for better retrieval quality."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)


def _chunk_signature(content: str, metadata: dict) -> tuple:
    index = metadata.get("index")
    if isinstance(index, str) and index.isdigit():
        index = int(index)
    return (
        str(metadata.get("source", "")),
        str(metadata.get("category", "")),
        index,
        content,
    )


def _index_chunk_differences(store: Chroma) -> tuple[int, int]:
    """Return missing-current and obsolete Tashfeen chunk counts."""
    expected_chunks = _split_documents(get_company_documents())
    expected = Counter(
        _chunk_signature(chunk.page_content, chunk.metadata)
        for chunk in expected_chunks
    )
    stored = store._collection.get(include=["documents", "metadatas"])
    stored_chunks = Counter(
        _chunk_signature(content, metadata)
        for content, metadata in zip(
            stored["documents"],
            stored["metadatas"],
        )
    )
    return (
        sum((expected - stored_chunks).values()),
        sum((stored_chunks - expected).values()),
    )


def _warn_if_index_is_stale(store: Chroma) -> None:
    try:
        missing, obsolete = _index_chunk_differences(store)
    except Exception:
        logger.exception("Could not validate the persisted Chroma index")
        return
    if missing or obsolete:
        logger.warning(
            "Persisted Chroma index is stale: missing_current_chunks=%d "
            "obsolete_chunks=%d; run POST /admin/reindex",
            missing,
            obsolete,
        )


def build_vector_store() -> Chroma:
    """Build a brand new Chroma vector store from the Tashfeen knowledge base."""
    documents = get_company_documents()
    chunks = _split_documents(documents)
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings,
        persist_directory=CHROMA_DB_PATH,
    )
    _warn_if_index_is_stale(store)
    return store


def load_vector_store() -> Chroma:
    """Load the existing Chroma store from disk, or build one if it's missing."""
    if os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH):
        store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=_embeddings,
        )
        _warn_if_index_is_stale(store)
        return store
    return build_vector_store()


def rebuild_vector_store() -> Chroma:
    """Delete the existing store and rebuild it from the current Tashfeen data.

    Call this after changing knowledge_base/sources/tashfeen_chunks.jsonl, or hit the
    POST /admin/reindex endpoint, which calls this for you.
    """
    if os.path.exists(CHROMA_DB_PATH):
        try:
            store = Chroma(
                persist_directory=CHROMA_DB_PATH,
                embedding_function=_embeddings,
            )
            store.delete_collection()
        except Exception:
            shutil.rmtree(CHROMA_DB_PATH)
    return build_vector_store()
