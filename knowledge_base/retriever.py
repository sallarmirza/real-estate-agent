"""Retrieval helpers on top of the Chroma vector store.

This is the piece that guarantees RAG runs *before* the model answers:
conversation_layer/tools.py's search_knowledge_base tool calls
retrieve_documents() and returns the result as tool output, which the
agent must read before it is allowed to produce a final answer
(enforced by the system prompt in conversation_layer/system_prompt.py).
"""

import re
from typing import List

from langchain_core.documents import Document

from knowledge_base.company_data import (
    get_company_documents,
    get_project_stage_documents,
    get_residential_documents,
)
from knowledge_base.vector_store import load_vector_store

# Loaded once per process. refresh() swaps this out after a reindex.
_store = load_vector_store()

_QUERY_STOP_WORDS = {
    "a", "an", "and", "are", "about", "all", "alternative", "alternatives",
    "area", "areas", "available", "availability", "can", "cheaper", "city",
    "cities", "could",
    "company", "details", "do", "does", "estate", "every", "for", "have",
    "i", "in", "information", "is", "it", "list", "location", "locations",
    "me", "of", "on", "options", "or", "other", "please", "project",
    "projects", "property", "properties", "real", "show", "similar", "tanveer",
    "associates", "tell", "the", "there", "to", "types", "want", "we",
    "societies", "society", "type", "what", "which", "with", "you", "your",
}


def refresh() -> None:
    """Reload the in-memory store reference after knowledge_base data changes."""
    global _store
    _store = load_vector_store()


def _record_key(document: Document) -> tuple:
    """Use source metadata to collapse vector chunks back to source records."""
    metadata = document.metadata
    source_fields = ("source", "category", "index")
    if all(field in metadata for field in source_fields):
        return tuple(metadata[field] for field in source_fields)
    return (metadata.get("source"), metadata.get("category"), document.page_content)


def retrieve_documents(query: str, top_k: int = 5) -> List[Document]:
    """Return exact source-record matches plus semantic matches.

    Chroma's top-k ranking is useful for open-ended questions, but it can
    omit other records that match a city, area, project, or feature. Search
    the existing source documents as well so those exact matches are not
    silently limited by the vector result count.
    """
    normalized_query = query.casefold()
    requested_stages = []
    if any(
        term in normalized_query
        for term in ("ongoing", "on-going", "on going", "underway", "under way")
    ):
        requested_stages.append("ongoing")
    if any(
        term in normalized_query
        for term in ("finishing", "in-finishing", "in finishing")
    ):
        requested_stages.append("finishing")
    if any(
        term in normalized_query for term in ("delivered", "completed projects")
    ):
        requested_stages.append("delivered")
    if "current projects" in normalized_query:
        requested_stages.extend(("ongoing", "finishing"))
    if requested_stages:
        documents = []
        seen_content = set()
        for stage in requested_stages:
            for document in get_project_stage_documents(stage):
                if document.page_content not in seen_content:
                    documents.append(document)
                    seen_content.add(document.page_content)
        return documents

    asks_for_residential = any(
        term in normalized_query
        for term in ("residential", "residental", "resdentional")
    )
    asks_for_other_property_type = any(
        term in normalized_query for term in ("commercial", "plot")
    )
    if asks_for_residential and not asks_for_other_property_type:
        return get_residential_documents()

    query_terms = [
        term
        for term in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized_query)
        if term not in _QUERY_STOP_WORDS and len(term) > 1
    ]
    source_documents = get_company_documents()
    exact_matches = []
    for document in source_documents:
        searchable_text = (
            document.page_content
            + " "
            + " ".join(str(value) for value in document.metadata.values())
        ).casefold()
        if any(
            re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", searchable_text)
            for term in query_terms
        ):
            exact_matches.append(document)

    retriever = _store.as_retriever(search_kwargs={"k": top_k})
    semantic_matches = retriever.invoke(query)

    documents = []
    seen_records = set()
    for document in exact_matches + semantic_matches:
        key = _record_key(document)
        if key not in seen_records:
            documents.append(document)
            seen_records.add(key)
    return documents


def format_context(documents: List[Document]) -> str:
    """Flatten retrieved documents while retaining their source metadata."""
    if not documents:
        return "No relevant information found in the knowledge base."
    formatted = []
    for document in documents:
        metadata = "; ".join(
            f"{key}={value}"
            for key, value in sorted(document.metadata.items())
        )
        formatted.append(
            f"[{metadata or 'category=Company information'}]\n{document.page_content}"
        )
    return "\n\n".join(formatted)
