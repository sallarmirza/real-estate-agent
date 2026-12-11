"""Source-grounded semantic and lexical retrieval for Tashfeen information."""

import logging
import re
from typing import List

from langchain_core.documents import Document

from knowledge_base.company_data import SOURCE_NAME, get_company_documents
from knowledge_base.vector_store import load_vector_store

logger = logging.getLogger(__name__)
_store = load_vector_store()

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "please",
    "tell", "that", "the", "this", "to", "what", "when", "where", "which",
    "who", "with", "would", "you", "your", "about", "mujhe", "mujhy", "kya",
    "hai", "hain", "hy", "batao", "bataye", "ka", "ki", "ko", "ke", "mein",
    "main", "aur", "bhi", "karo", "karain", "chahiye", "aap", "ap", "kese",
}

_TOPIC_TERMS = {
    "express entry": {"express", "entry", "crs", "comprehensive", "ranking", "system"},
    "provincial nominee": {"provincial", "nominee", "pnp", "province", "nomination"},
    "study permit": {"study", "permit", "student", "college", "university"},
    "work permit": {"work", "permit", "employer", "job", "c11", "business"},
    "visit visa": {"visit", "visitor", "visa", "trv", "travel"},
    "super visa": {"super", "visa", "parent", "grandparent"},
    "spouse sponsorship": {"spouse", "sponsorship", "partner", "family"},
    "judicial review": {"judicial", "review", "refusal", "federal", "court"},
    "gcms notes": {"gcms", "notes", "refusal", "officer", "reasons"},
    "start-up denmark": {"start", "denmark", "founder", "startup", "business"},
    "consultation": {"consultation", "assessment", "appointment", "contact", "lawyer"},
}


def _tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[a-z0-9]+(?:[+-][a-z0-9]+)*", text)
        if token.casefold() not in _STOP_WORDS and len(token) > 1
    }


def refresh() -> None:
    """Reload the in-memory vector store reference after a reindex."""
    global _store
    _store = load_vector_store()


def _document_key(document: Document) -> tuple[str, str, int | str]:
    metadata = document.metadata
    index = metadata.get("index")
    if isinstance(index, str) and index.isdigit():
        index = int(index)
    return (
        str(metadata.get("source", "")),
        str(metadata.get("category", "")),
        index if index is not None else document.page_content,
    )


def retrieve_documents(query: str, top_k: int = 12) -> List[Document]:
    """Retrieve relevant original fact records, combining semantic and exact terms."""
    if not query.strip():
        return []

    source_documents = get_company_documents()
    by_key = {_document_key(document): document for document in source_documents}
    scores: dict[tuple[str, str, int | str], float] = {}
    terms = _tokens(query)
    expanded_terms = set(terms)
    query_lower = query.casefold()

    for topic, topic_terms in _TOPIC_TERMS.items():
        if topic in query_lower or any(term.casefold() in query_lower for term in topic_terms):
            expanded_terms.update(term.casefold() for term in topic_terms)

    for document in source_documents:
        key = _document_key(document)
        content_tokens = _tokens(
            " ".join(
                (
                    document.page_content,
                    str(document.metadata.get("category", "")),
                    str(document.metadata.get("page_title", "")),
                )
            )
        )
        matches = expanded_terms.intersection(content_tokens)
        if not matches:
            continue
        score = len(matches) / max(len(expanded_terms) ** 0.5, 1)
        category = str(document.metadata.get("category", "")).casefold()
        if category and any(
            term in query_lower
            for term in _tokens(category)
        ):
            score += 1.5
        scores[key] = score

    semantic = _store.similarity_search(query, k=max(top_k * 3, 24))
    for rank, chunk in enumerate(semantic):
        if chunk.metadata.get("source") != SOURCE_NAME:
            continue
        source = by_key.get(_document_key(chunk))
        if source is None:
            chunk_text = chunk.page_content.strip().casefold()
            source = next(
                (
                    candidate for candidate in source_documents
                    if candidate.metadata.get("category") == chunk.metadata.get("category")
                    and chunk_text in candidate.page_content.casefold()
                ),
                None,
            )
        if source is None:
            logger.warning(
                "Could not map semantic Tashfeen chunk to source record: category=%s",
                chunk.metadata.get("category"),
            )
            continue
        key = _document_key(source)
        semantic_score = 1.0 / (rank + 1)
        scores[key] = max(scores.get(key, 0), scores.get(key, 0) + semantic_score)

    if not scores:
        return []
    ordered_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [by_key[key] for key in ordered_keys[:max(1, top_k)]]


def format_context(documents: List[Document]) -> str:
    """Format retrieved facts with their source topic for transparent grounding."""
    if not documents:
        return "No matching Tashfeen source records were found."
    return "\n".join(
        f"[{document.metadata.get('category', 'Tashfeen information')}] "
        f"{document.page_content}"
        for document in documents
    )
