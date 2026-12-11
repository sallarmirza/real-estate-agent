import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

# app.settings loads .env and validates OPENAI_API_KEY -- import first.
from app import settings  # noqa: F401
from knowledge_base.vector_store import rebuild_vector_store
from knowledge_base import retriever as knowledge_base_retriever
from lead_intelligence.lead_schema import Lead  # noqa: F401 (kept for API docs typing)
from memory.long_term_memory import close_pool as close_lead_pool, list_leads, _get_pool
from memory.short_term_memory import close_checkpointer
from schema.api_schema import LeadOut
from webhook.dashboard_router import router as dashboard_router
from webhook.dashboard_stream import router as stream_router, start_dashboard_stream, stop_dashboard_stream
from webhook.messenger_webhook import router as messenger_router
from webhook.web_chat_webhook import router as web_chat_router
from webhook.whatsapp_webhook import router as whatsapp_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _get_pool()  # warm up DB pool + run migrations before first request
        await start_dashboard_stream()
        yield
    finally:
        try:
            await stop_dashboard_stream()
        finally:
            try:
                close_checkpointer()
            finally:
                close_lead_pool()


app = FastAPI(title="Tashfeen Immigration Assistant", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(whatsapp_router)
app.include_router(messenger_router)
app.include_router(web_chat_router)
app.include_router(dashboard_router)
app.include_router(stream_router)


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Tashfeen Immigration Assistant is running."}


@app.get("/dashboard", response_class=HTMLResponse)
def tashfeen_dashboard():
    """Serve the Tashfeen live inquiry dashboard."""
    from pathlib import Path
    dashboard_path = Path(__file__).resolve().parent.parent / "frontend" / "dashboard.html"
    return HTMLResponse(content=dashboard_path.read_text(encoding="utf-8"))


# ---------- Admin / ops routes ----------

@app.post("/admin/reindex")
def reindex_knowledge_base():
    """Rebuild the vector database after changing the Tashfeen source records."""
    try:
        rebuild_vector_store()
        knowledge_base_retriever.refresh()
        return {"message": "Knowledge base reindexed successfully."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": f"Reindexing failed: {e}"})


@app.get("/admin/leads", response_model=list[LeadOut])
def get_leads(stage: str | None = None):
    """List captured leads, optionally filtered by stage (new/engaged/qualified/...)."""
    return list_leads(stage=stage)


# Serve the embeddable web chat widget at /widget
app.mount("/widget", StaticFiles(directory="frontend", html=True), name="widget")
