# Tashfeen Immigration Solutions Assistant

A source-grounded immigration information and inquiry assistant for Tashfeen
Immigration Solutions. The service uses FastAPI, LangGraph, LangChain,
ChromaDB and PostgreSQL, and can serve web chat, WhatsApp and Facebook
Messenger channels.

## What it does

- Retrieves information from the supplied Tashfeen website knowledge base.
- Combines semantic retrieval with exact-term matching and returns the original
  source records with their section labels.
- Avoids visa guarantees and unsupported claims about eligibility, fees,
  processing times, documentation or government policy.
- Gives clear, professional answers tailored to the user's stated immigration
  question and circumstances, while distinguishing uncertainty.
- Builds immigration leads from details users choose to share: name, phone,
  visa/immigration type, destination country, optional budget and case notes.
- Always asks each eligible lead once for a preferred calling time; the user
  may decline. Budget and additional case details are optional intake questions.
  Shared details are saved, and qualification questions stop when intake is done.
- Updates the live dashboard as lead information arrives, including preferred
  calling time.
- Refreshes a live bullet summary of the user's interests, questions,
  preferences and constraints as each inquiry develops.
- Keeps conversation memory and inquiry records in PostgreSQL.
- Serves a web chat widget and receives WhatsApp and Messenger webhooks.

## Run locally

Install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure environment variables in `.env` for `OPENAI_API_KEY`,
`DATABASE_URL`, and any channels you enable. Set `TASHFEEN_REPORT_TO_EMAIL`
to the inbox for inquiry notifications. Set `ANSWER_STYLE` to control reply
length, tone and formatting; the default is concise and professional. Restart
the app after changing `.env`. This setting does not override accuracy,
immigration safeguards, language matching or lead-flow rules. Do not commit
credentials.

Build the Tashfeen vector index and start the API:

```powershell
python -m jobs.rebuild_knowledge_base_job
python run_server.py
```

The canonical retrieval records are
`knowledge_base/sources/tashfeen_chunks.jsonl`; the accompanying Markdown
source is `knowledge_base/sources/tashfeen_knowledge_base.md`. Run the rebuild
command after changing the JSONL records. The API also exposes
`POST /admin/reindex` to rebuild the index, `/chat` and `/widget` for web chat,
the WhatsApp and Messenger webhook endpoints, and `/admin/leads` for saved
inquiries. The dashboard is available at `/dashboard`.

## Main components

- `conversation_layer/`: retrieval-first assistant, prompts and tools.
- `knowledge_base/`: Tashfeen source records, retrieval and Chroma store.
- `memory/`: PostgreSQL conversation checkpoint and inquiry persistence.
- `webhook/`: web chat, Messenger, WhatsApp and reporting endpoints.
- `frontend/`: web chat widget and inquiry dashboard.
- `tests/`: focused retrieval, prompt, channel and lifecycle tests.
