"""Load Tashfeen Immigration Solutions source records for retrieval."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from langchain_core.documents import Document

SOURCE_DIR = Path(__file__).resolve().parent / "sources"
CHUNKS_PATH = SOURCE_DIR / "tashfeen_chunks.jsonl"
SOURCE_NAME = "tashfeen_website_content"


def _load_company_documents() -> List[Document]:
    """Load the supplied JSONL records with stable source metadata."""
    documents: List[Document] = []
    with CHUNKS_PATH.open(encoding="utf-8") as source_file:
        for line_number, line in enumerate(source_file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {CHUNKS_PATH} at line {line_number}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {CHUNKS_PATH} at line {line_number}"
                )

            text = record.get("text")
            section = record.get("section")
            record_id = record.get("id")
            url = record.get("url")
            if (
                not isinstance(text, str)
                or not text.strip()
                or not isinstance(section, str)
                or not section.strip()
                or not isinstance(record_id, (int, str))
                or isinstance(record_id, bool)
                or not isinstance(url, str)
                or not url.strip()
            ):
                raise ValueError(
                    f"Missing or invalid required fields in {CHUNKS_PATH} "
                    f"at line {line_number}"
                )

            metadata = {
                "source": SOURCE_NAME,
                "category": section,
                "index": record_id,
                "url": url,
            }
            for field in ("page_title", "type", "published", "modified"):
                value = record.get(field)
                if isinstance(value, (str, int, float, bool)):
                    metadata[field] = value

            documents.append(Document(page_content=text, metadata=metadata))

    if not documents:
        raise ValueError(f"No source records found in {CHUNKS_PATH}")
    return documents


_COMPANY_DOCUMENTS = _load_company_documents()

CATEGORIZED_INFO: Dict[str, List[str]] = defaultdict(list)
for _document in _COMPANY_DOCUMENTS:
    CATEGORIZED_INFO[str(_document.metadata["category"])].append(
        _document.page_content
    )
CATEGORIZED_INFO = dict(CATEGORIZED_INFO)


def get_company_documents() -> List[Document]:
    """Return all Tashfeen source records with stable metadata."""
    return list(_COMPANY_DOCUMENTS)


def build_category_index() -> Dict[str, List[Document]]:
    """Build category-indexed documents once."""
    index: Dict[str, List[Document]] = defaultdict(list)
    for document in _COMPANY_DOCUMENTS:
        index[str(document.metadata["category"]).casefold()].append(document)
    return dict(index)


CATEGORY_INDEX = build_category_index()
