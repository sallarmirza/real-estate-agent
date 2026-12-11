# NourDoc AI Assistant

A source-grounded support and sales assistant for NourDoc. The service uses
FastAPI, LangGraph, LangChain, ChromaDB and PostgreSQL, and can serve the web
chat, WhatsApp and Facebook Messenger channels.

## What it does

- Retrieves NourDoc information from `knowledge_base/company_data.py` before
  answering substantive questions.
- Combines semantic retrieval with exact matching over source records, then
  returns the original facts with their topic labels.
- Uses the same NourDoc-specific response rules across the chat channels:
  no unsupported product, pricing, security, clinical or integration claims;
  pending or proposed terms must stay qualified.
- Saves follow-up inquiries when a user explicitly requests sales, a demo,
  enterprise or partnership contact.
- Keeps conversation memory and CRM inquiry records in PostgreSQL.
- Serves a web chat widget and receives WhatsApp and Messenger webhooks.

## Run locally

Install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure environment variables in `.env` for `OPENAI_API_KEY`,
`DATABASE_URL`, and any channels you enable. Do not commit credentials.

Build the NourDoc vector index and start the API:

```powershell
python -m jobs.rebuild_knowledge_base_job
python run_server.py
```

The server exposes `/chat` and `/widget` for web chat, `/webhook/whatsapp`
and `/webhook/messenger` for channel integrations, `/admin/reindex` to rebuild
the source index, and `/admin/leads` for saved inquiries. The live lead,
platform and engagement dashboard is available at `/dashboard`. It uses SSE
updates from `/estate/dashboard/stream` with a 5-second REST polling fallback.

## Knowledge and accuracy

`knowledge_base/company_data.py` is the canonical source set. Records preserve
the qualifiers present in the supplied NourDoc website content, including
proposed trial allowances, pricing subject to approval, optional entitlements,
architectural capacity claims, and published security statements that need
contractual verification. Update that source and run
`python -m jobs.rebuild_knowledge_base_job` whenever the knowledge changes.

Conversation threads use a versioned NourDoc namespace so earlier assistant
conversation history is not reused as NourDoc evidence.

## Main components

- `conversation_layer/`: NourDoc prompt, retrieval-first agent graph and tools.
- `knowledge_base/`: curated source records, generic retriever and Chroma store.
- `memory/`: PostgreSQL conversation checkpoint and inquiry persistence.
- `webhook/`: web chat, Messenger, WhatsApp and internal reporting endpoints.
- `frontend/`: NourDoc-branded web chat widget.
- `tests/`: focused retrieval, prompt, channel and lifecycle tests.
