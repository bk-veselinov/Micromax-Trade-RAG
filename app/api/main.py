"""FastAPI app: /health, /search, /ask (/chat follows in Phase 5)."""

import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated

import chromadb
import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from google.genai import errors as genai_errors

from app.api.schemas import (
    AskRequest,
    AskResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from app.config import settings
from app.rag.embeddings import client as gemini_client
from app.rag.pipeline import answer
from app.rag.retriever import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # it logs every Chroma/Gemini call
log = logging.getLogger("app.api")

CHROMA_URL = f"http://{settings.chroma_host}:{settings.chroma_port}"
NOT_READY = "Search index not available – is Chroma running and has the ingest been run?"
LLM_UNAVAILABLE = "Language model unavailable, try again later."
CHROMA_UNAVAILABLE = "Vector store unavailable."


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=2.0)  # for /health
    app.state.retriever = None  # built on first use
    app.state.retriever_lock = threading.Lock()
    gemini_client()  # one Gemini client per process
    yield
    await app.state.http.aclose()


app = FastAPI(title="Micromax Catalog RAG", version="0.4.0", lifespan=lifespan)


# ---------- shared retriever ----------

def get_retriever(request: Request) -> Retriever:
    """Build the retriever once and reuse it; 503 while Chroma or the index isn't ready."""
    state = request.app.state
    if state.retriever is None:
        with state.retriever_lock:
            if state.retriever is None:  # another thread may have built it
                try:
                    col = chromadb.HttpClient(
                        host=settings.chroma_host, port=settings.chroma_port
                    ).get_collection(settings.chroma_collection)
                    state.retriever = Retriever(col)
                    log.info("Retriever ready: %d chunks", len(state.retriever.ids))
                except Exception as e:
                    log.warning("Retriever not ready: %s", e)
                    raise HTTPException(status_code=503, detail=NOT_READY) from e
    return state.retriever


RetrieverDep = Annotated[Retriever, Depends(get_retriever)]


# ---------- error handlers ----------

@app.exception_handler(genai_errors.APIError)
async def gemini_unavailable(request: Request, exc: genai_errors.APIError):
    log.error("Gemini error %s: %s", exc.code, exc)
    return JSONResponse(status_code=503, content={"detail": LLM_UNAVAILABLE})


@app.exception_handler(httpx.TransportError)
async def connection_failed(request: Request, exc: httpx.TransportError):
    """Chroma and Gemini both use httpx, so the failed URL tells which one is down."""
    try:
        is_chroma = str(exc.request.url).startswith(CHROMA_URL)
    except RuntimeError:  # no request attached to the exception
        is_chroma = True
    log.error("%s connection error: %s", "Chroma" if is_chroma else "Gemini", exc)
    detail = CHROMA_UNAVAILABLE if is_chroma else LLM_UNAVAILABLE
    return JSONResponse(status_code=503, content={"detail": detail})


# ---------- endpoints ----------

@app.get("/health")
async def health(request: Request) -> JSONResponse:
    try:
        r = await request.app.state.http.get(f"{CHROMA_URL}/api/v2/heartbeat")
        chroma = "ok" if r.status_code == 200 else f"error {r.status_code}"
    except httpx.HTTPError:
        chroma = "down"
    body = {
        "api": "ok",
        "chroma": chroma,
        "index": "loaded" if request.app.state.retriever else "not loaded",
    }
    return JSONResponse(body, status_code=200 if chroma == "ok" else 503)


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, retriever: RetrieverDep) -> SearchResponse:
    start = time.perf_counter()
    mode = req.mode or settings.retrieval_mode
    hits = retriever.search(req.query, k=req.k, source=req.source, mode=mode)
    log.info("search mode=%s source=%s hits=%s ms=%.0f", mode, req.source,
             [h.chunk_id for h in hits], (time.perf_counter() - start) * 1000)
    return SearchResponse(query=req.query, mode=mode, hits=[SearchHit.from_hit(h) for h in hits])


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, retriever: RetrieverDep) -> AskResponse:
    start = time.perf_counter()
    result = answer(req.question, retriever, source=req.source)
    log.info("ask q=%r sources=%s ms=%.0f", req.question[:200],
             [s["chunk_id"] for s in result["sources"]], (time.perf_counter() - start) * 1000)
    return AskResponse(**result)


# TODO(phase-5): POST /chat via ADK Runner + InMemorySessionService, keyed by session_id
