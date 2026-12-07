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
    "how", "many", "much", "where", "why", "would",
    "i", "in", "information", "is", "it", "list", "location", "locations",
    "me", "of", "on", "options", "or", "other", "please", "project",
    "projects", "property", "properties", "real", "show", "similar", "tanveer",
    "associates", "tell", "the", "there", "to", "types", "want", "we",
    "societies", "society", "stage", "type", "what", "which", "with", "you", "your",
    "aap", "ap", "apko", "bata", "batao", "bataye", "chahiye", "hai",
    "hain", "ka", "kahaan", "kahan", "kar", "karo", "ke", "ki", "kis",
    "ko", "kya", "mein", "me", "mujhe", "se", "toh", "ye", "yeh", "woh",
    "wo",
}


def _term_variants(term: str) -> set[str]:
    """Match simple singular/plural forms in source records."""
    variants = {term}
    if term.endswith("ies") and len(term) > 4:
        variants.add(term[:-3] + "y")
    elif term.endswith("s") and not term.endswith(("ss", "us")) and len(term) > 3:
        variants.add(term[:-1])
    elif term.endswith(("s", "x", "z", "ch", "sh")):
        variants.add(term + "es")
    else:
        variants.add(term + "s")
    return variants


def _normalized_source_text(document: Document) -> str:
    searchable_text = document.page_content + " " + " ".join(
        str(value) for value in document.metadata.values()
    )
    return " ".join(
        re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", searchable_text.casefold())
    )


def _contains_term(term: str, source_text: str) -> bool:
    return any(
        re.search(
            r"(?<!\w)" + re.escape(variant) + r"(?!\w)",
            source_text,
        )
        for variant in _term_variants(term)
    )


def _matching_query_phrases(
    query_terms: List[str],
    source_texts: List[str],
) -> set[str]:
    """Find multi-token query phrases that exist verbatim in source records."""
    candidates = []
    max_phrase_length = min(len(query_terms), 5)
    for phrase_length in range(max_phrase_length, 1, -1):
        for start in range(len(query_terms) - phrase_length + 1):
            phrase = " ".join(query_terms[start:start + phrase_length])
            if any(f" {phrase} " in f" {source_text} " for source_text in source_texts):
                candidates.append((start, phrase_length, phrase))

    selected = []
    occupied_positions = set()
    for start, phrase_length, phrase in sorted(
        candidates,
        key=lambda item: (-item[1], item[0]),
    ):
        positions = set(range(start, start + phrase_length))
        if not positions & occupied_positions:
            selected.append(phrase)
            occupied_positions.update(positions)
    return set(selected)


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
    """Return exact source-record matches, using semantic search as fallback.

    Named project and area phrases are matched as phrases to avoid collisions
    such as "Eaden Heights" matching every record containing "Heights".
    Exact source matches are not truncated by Chroma's top-k limit.
    """
    normalized_query = query.casefold()
    query_terms = [
        term
        for term in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized_query)
        if term not in _QUERY_STOP_WORDS and len(term) > 1
    ]
    source_documents = get_company_documents()
    normalized_sources = [
        _normalized_source_text(document)
        for document in source_documents
    ]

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

    stage_terms = {
        "ongoing", "on-going", "on", "going", "underway", "under", "way",
        "finishing", "in-finishing", "delivered", "completed", "current",
        "status", "stage",
    }
    stage_specific_terms = [
        term for term in query_terms if term not in stage_terms
    ]
    if requested_stages:
        stage_documents = []
        seen_content = set()
        for stage in requested_stages:
            for document in get_project_stage_documents(stage):
                if document.page_content not in seen_content:
                    stage_documents.append(document)
                    seen_content.add(document.page_content)
        if not stage_specific_terms:
            return stage_documents
        source_documents = stage_documents
        normalized_sources = [
            _normalized_source_text(document)
            for document in source_documents
        ]
        matching_terms = stage_specific_terms
    else:
        matching_terms = query_terms

    matched_phrases = _matching_query_phrases(
        matching_terms,
        normalized_sources,
    )

    asks_for_residential = any(
        term in normalized_query
        for term in ("residential", "residental", "resdentional")
    )
    asks_for_other_property_type = any(
        term in normalized_query for term in ("commercial", "plot")
    )
    residential_terms = {"residential", "residental", "resdentional"}
    if (
        asks_for_residential
        and not asks_for_other_property_type
        and not requested_stages
        and not matched_phrases
    ):
        specific_terms = [
            term for term in query_terms if term not in residential_terms
        ]
        residential_documents = get_residential_documents()
        if not specific_terms:
            return residential_documents
        residential_matches = [
            document
            for document in residential_documents
            if any(
                any(
                    re.search(
                        r"(?<!\w)" + re.escape(variant) + r"(?!\w)",
                        _normalized_source_text(document),
                    )
                    for variant in _term_variants(term)
                )
                for term in specific_terms
            )
        ]
        if residential_matches:
            return residential_matches

    if matched_phrases:
        numeric_entity_terms = {
            term
            for phrase in matched_phrases
            for term in phrase.split()
            if any(character.isdigit() for character in term)
        }
        phrase_matches = [
            document
            for document, source_text in zip(source_documents, normalized_sources)
            if (
                any(
                    f" {phrase} " in f" {source_text} "
                    for phrase in matched_phrases
                )
                or any(
                    re.search(
                        r"(?<!\w)" + re.escape(variant) + r"(?!\w)",
                        source_text,
                    )
                    for term in numeric_entity_terms
                    for variant in _term_variants(term)
                )
            )
        ]
        exact_matches = phrase_matches
    else:
        exact_matches = []
        for document, searchable_text in zip(source_documents, normalized_sources):
            term_match = (
                all
                if len(matching_terms) > 1
                else any
            )
            if matching_terms and term_match(
                _contains_term(term, searchable_text)
                for term in matching_terms
            ):
                exact_matches.append(document)

    semantic_matches = []
    if not exact_matches and not matched_phrases and not requested_stages:
        retriever = _store.as_retriever(search_kwargs={"k": top_k})
        semantic_matches = retriever.invoke(query)

    documents = []
    seen_records = set()
    for document in exact_matches + semantic_matches:
        key = _record_key(document)
        if key not in seen_records:
            documents.append(document)
            seen_records.add(key)

    asks_about_lead_process = any(
        phrase in normalized_query
        for phrase in ("lead", "crm", "qualification", "contact details")
    )
    if not asks_about_lead_process:
        documents = [
            document
            for document in documents
            if str(document.metadata.get("category", "")).casefold()
            != "lead qualification questions"
        ]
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
