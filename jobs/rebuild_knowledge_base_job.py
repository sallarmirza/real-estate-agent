"""Rebuild the knowledge base vector store from the command line.

Run this after updating knowledge_base/sources/tashfeen_chunks.jsonl:

    python -m jobs.rebuild_knowledge_base_job

(Equivalent to hitting POST /admin/reindex on a running server, but handy
when you want to refresh the local Tashfeen Chroma index offline.)
"""

from app import settings  # noqa: F401  (loads .env, validates OPENAI_API_KEY)
from knowledge_base.vector_store import rebuild_vector_store

if __name__ == "__main__":
    print("Rebuilding knowledge base vector store...")
    rebuild_vector_store()
    print("Done. The Tashfeen Chroma index has been refreshed.")
