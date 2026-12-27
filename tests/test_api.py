"""Tests for app.api. No network: Gemini and Chroma are mocked."""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

from app.api import main
from app.config import settings
from app.rag.retriever import Hit

HIT = Hit(
    chunk_id="product:1",
    text="Челно уплътнение " * 50,
    metadata={"type": "product", "title": "Уплътнение К1", "permalink": "https://example.com/k1"},
    score=0.032786,
    distance=0.212345,
    vector_rank=1,
    bm25_rank=None,
)
SOURCE = {"title": "Уплътнение К1", "url": "https://example.com/k1", "chunk_id": "product:1"}


class FakeRetriever:
    def __init__(self, hits=(HIT,), error=None):
        self.ids = [h.chunk_id for h in hits]
        self.hits = list(hits)
        self.error = error
        self.calls = []

    def search(self, query, k=None, source=None, mode=None):
        self.calls.append({"query": query, "k": k, "source": source, "mode": mode})
        if self.error:
            raise self.error
        return self.hits


@pytest.fixture
def client(monkeypatch):
    """The app with no Gemini client, a healthy Chroma heartbeat and no retriever override."""
    monkeypatch.setattr(main, "gemini_client", lambda: None)
    with TestClient(main.app, raise_server_exceptions=False) as c:
        set_heartbeat(lambda request: httpx.Response(200))
        yield c
    main.app.dependency_overrides.clear()


@pytest.fixture
def retriever(client):
    fake = FakeRetriever()
    main.app.dependency_overrides[main.get_retriever] = lambda: fake
    return fake


def set_heartbeat(handler):
    main.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))


def connect_error(url):
    return httpx.ConnectError("refused", request=httpx.Request("POST", url))


def refuse(request):
    raise httpx.ConnectError("refused", request=request)


# ---------- /health ----------

def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"api": "ok", "chroma": "ok", "index": "not loaded"}


@pytest.mark.parametrize(
    ("handler", "status"),
    [(refuse, "down"), (lambda request: httpx.Response(500), "error 500")],
)
def test_health_503_when_chroma_is_unhealthy(client, handler, status):
    set_heartbeat(handler)
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["chroma"] == status


# ---------- /search ----------

def test_search_maps_hits(client, retriever):
    r = client.post("/search", json={"query": "  челно уплътнение "})
    assert r.status_code == 200
    assert r.json() == {
        "query": "челно уплътнение",
        "mode": settings.retrieval_mode,
        "hits": [{
            "chunk_id": "product:1",
            "title": "Уплътнение К1",
            "url": "https://example.com/k1",
            "source": "product",
            "score": 0.0328,
            "distance": 0.2123,
            "vector_rank": 1,
            "bm25_rank": None,
            "text": HIT.text[:500],
        }],
    }


def test_search_passes_options(client, retriever):
    body = {"query": "WILO", "k": 3, "source": "branch", "mode": "bm25"}
    r = client.post("/search", json=body)
    assert r.status_code == 200
    assert r.json()["mode"] == "bm25"
    assert retriever.calls == [body]


def test_search_hit_without_url(client, retriever):
    retriever.hits = [Hit("knowledge:x", "текст", {"type": "knowledge"}, 0.1, 0.2, None, 1)]
    hit = client.post("/search", json={"query": "x"}).json()["hits"][0]
    assert hit["url"] is None
    assert hit["title"] is None


def test_search_no_hits(client, retriever):
    retriever.hits = []
    r = client.post("/search", json={"query": "времето утре"})
    assert r.status_code == 200
    assert r.json()["hits"] == []


# ---------- /ask ----------

def test_ask_returns_answer_and_sources(client, retriever, monkeypatch):
    calls = []

    def fake_answer(question, used_retriever, source=None):
        calls.append((question, used_retriever, source))
        return {"answer": "Да [1].", "sources": [SOURCE]}

    monkeypatch.setattr(main, "answer", fake_answer)
    r = client.post("/ask", json={"question": "Ремонтирате ли помпи?", "source": "service"})
    assert r.status_code == 200
    assert r.json() == {"answer": "Да [1].", "sources": [SOURCE]}
    assert calls == [("Ремонтирате ли помпи?", retriever, "service")]


def test_ask_logs_chunk_ids_and_truncates_question(client, retriever, monkeypatch, caplog):
    monkeypatch.setattr(main, "answer", lambda *a, **kw: {"answer": "Да", "sources": [SOURCE]})
    with caplog.at_level(logging.INFO, logger="app.api"):
        client.post("/ask", json={"question": "я" * 300})
    [message] = [r.getMessage() for r in caplog.records if r.name == "app.api"]
    assert "product:1" in message
    assert "ms=" in message
    assert message.count("я") == 200


# ---------- validation ----------

@pytest.mark.parametrize(
    ("path", "body", "field"),
    [
        ("/search", {}, "query"),
        ("/search", {"query": "   "}, "query"),
        ("/search", {"query": "x" * 501}, "query"),
        ("/search", {"query": "x", "k": 0}, "k"),
        ("/search", {"query": "x", "k": 21}, "k"),
        ("/search", {"query": "x", "mode": "fuzzy"}, "mode"),
        ("/search", {"query": "x", "source": "blog"}, "source"),
        ("/ask", {"question": " "}, "question"),
        ("/ask", {"question": "x" * 1001}, "question"),
        ("/ask", {"question": "x", "source": "blog"}, "source"),
    ],
)
def test_bad_input_is_422_and_names_the_field(client, retriever, path, body, field):
    r = client.post(path, json=body)
    assert r.status_code == 422
    assert [e["loc"] for e in r.json()["detail"]] == [["body", field]]
    assert retriever.calls == []


# ---------- dependency failures ----------

@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (connect_error(f"{main.CHROMA_URL}/api/v2/x"), main.CHROMA_UNAVAILABLE),
        (httpx.ReadTimeout("slow"), main.CHROMA_UNAVAILABLE),  # no request attached
        (connect_error("https://gemini.example/v1"), main.LLM_UNAVAILABLE),
        (genai_errors.ServerError(503, {"error": {"message": "x"}}), main.LLM_UNAVAILABLE),
    ],
)
@pytest.mark.parametrize(
    ("path", "body"), [("/search", {"query": "x"}), ("/ask", {"question": "x"})]
)
def test_outage_is_503(client, retriever, path, body, error, detail):
    retriever.error = error
    r = client.post(path, json=body)
    assert r.status_code == 503
    assert r.json() == {"detail": detail}


def test_unexpected_error_stays_500(client, retriever):
    retriever.error = KeyError("bug")
    assert client.post("/search", json={"query": "x"}).status_code == 500


# ---------- shared retriever ----------

class FakeChroma:
    def __init__(self, **kwargs):
        pass

    def get_collection(self, name):
        return name


def test_failed_build_is_retried_then_cached(client, monkeypatch):
    def down(**kwargs):
        raise ValueError("Could not connect to a Chroma server.")

    monkeypatch.setattr(main.chromadb, "HttpClient", down)
    r = client.post("/search", json={"query": "x"})
    assert r.status_code == 503
    assert r.json() == {"detail": main.NOT_READY}
    assert client.get("/health").json()["index"] == "not loaded"

    built = []

    def build(collection):
        built.append(collection)
        return FakeRetriever()

    monkeypatch.setattr(main.chromadb, "HttpClient", FakeChroma)
    monkeypatch.setattr(main, "Retriever", build)
    for _ in range(2):
        assert client.post("/search", json={"query": "x"}).status_code == 200
    assert built == [settings.chroma_collection]
    assert client.get("/health").json()["index"] == "loaded"


def test_concurrent_first_requests_build_once(client, monkeypatch):
    built = []
    barrier = threading.Barrier(4)

    def slow_build(collection):
        built.append(collection)
        time.sleep(0.1)  # keep the lock while the other threads arrive
        return FakeRetriever()

    monkeypatch.setattr(main.chromadb, "HttpClient", FakeChroma)
    monkeypatch.setattr(main, "Retriever", slow_build)

    class FakeRequest:
        app = main.app

    def get(_):
        barrier.wait(timeout=5)
        return main.get_retriever(FakeRequest())

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(get, range(4)))
    assert len(built) == 1
    assert all(r is results[0] for r in results)
