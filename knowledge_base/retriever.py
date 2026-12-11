"""Source-grounded semantic and lexical retrieval for NourDoc information."""

import logging
import re
from typing import List

from langchain_core.documents import Document

from knowledge_base.company_data import CATEGORIZED_INFO, get_company_documents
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
    "pricing": {"price", "pricing", "plan", "plans", "subscription", "subscriptions", "cost", "fee", "fees", "minute", "minutes", "billing", "PKR", "USD"},
    "trial": {"trial", "free", "extended", "evaluation", "minutes"},
    "security": {"security", "privacy", "compliance", "encryption", "governance", "TLS", "AES"},
    "integration": {"integration", "integrations", "EHR", "EMR", "HIMS", "HL7", "FHIR", "API", "connect"},
    "coding": {"coding", "ICD", "CPT", "billing", "claims", "revenue"},
    "deployment": {"deployment", "cloud", "on-premises", "hybrid", "infrastructure"},
    "support": {"support", "contact", "help", "sales", "demo", "email"},
    "partnership": {"partner", "partnership", "collaboration", "research", "clinical"},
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
            document.page_content + " " + str(document.metadata.get("category", ""))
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
                "Could not map semantic NourDoc chunk to source record: category=%s",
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
        return "No matching NourDoc source records were found."
    return "\n".join(
        f"[{document.metadata.get('category', 'NourDoc information')}] "
        f"{document.page_content}"
        for document in documents
    )
