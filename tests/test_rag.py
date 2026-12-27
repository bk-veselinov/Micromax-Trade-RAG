"""Tests for app.rag. No network: Gemini and the retriever are mocked."""

from types import SimpleNamespace

import pytest

from app.rag import pipeline
from app.rag.prompts import NOT_FOUND, PRICE_FALLBACK
from app.rag.retriever import Hit

FALLBACK = {"answer": PRICE_FALLBACK, "sources": []}


def make_hit(text="Челно уплътнение за помпа"):
    metadata = {"type": "product", "title": "Уплътнение К1", "permalink": "https://example.com/k1"}
    return Hit("product:1", text, metadata, 0.03, 0.2, 1, 1)


@pytest.fixture
def ask(monkeypatch):
    """Run answer() with a canned Gemini reply; ask.llm_calls records the Gemini requests."""

    def run(reply, hits=None):
        def generate_content(**kwargs):
            run.llm_calls.append(kwargs)
            return SimpleNamespace(text=reply)

        gemini = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        monkeypatch.setattr(pipeline, "client", lambda: gemini)
        found = [make_hit()] if hits is None else hits
        retriever = SimpleNamespace(search=lambda *args, **kwargs: found)
        return pipeline.answer("Колко струва?", retriever)

    run.llm_calls = []
    return run


# ---------- price fallback ----------

@pytest.mark.parametrize(
    "reply",
    [
        "Цената е 25 лв. [1]",
        "Цената е 25лв [1]",
        "Струва 12,50 € [1]",
        "Струва 12.50 EUR [1]",
        "Струва 30 евро [1]",
        "Струва 1 200 лева [1]",
        "Струва 40 BGN [1]",
        "Струва €25 [1]",
        "Струва € 12,50 [1]",
        "Струва EUR 25 [1]",
        "Струва eur25 [1]",
        "Струва BGN 40 [1]",
    ],
)
def test_price_in_answer_triggers_fallback(ask, reply):
    assert ask(reply) == FALLBACK
    assert len(ask.llm_calls) == 1


def test_price_in_chunk_triggers_fallback_without_calling_gemini(ask):
    hits = [make_hit(), make_hit("Уплътнение, 25 лв.")]
    assert ask("Да [1].", hits) == FALLBACK
    assert ask.llm_calls == []


@pytest.mark.parametrize(
    "reply",
    [
        "Издържа налягане 25 bar и температура 120 °C [1].",
        "Размерът е 20 мм, код 12756 [1].",
        "Цените не се показват в сайта, изпратете запитване [1].",
        "Плащането е в евро или лева [1].",
        "Плащането е в EUR или BGN [1].",
    ],
)
def test_answer_without_price_is_returned_with_sources(ask, reply):
    source = {"title": "Уплътнение К1", "url": "https://example.com/k1", "chunk_id": "product:1"}
    assert ask(reply) == {"answer": reply, "sources": [source]}


def test_no_hits_is_not_found_not_price_fallback(ask):
    assert ask("25 лв.", hits=[]) == {"answer": NOT_FOUND, "sources": []}
    assert ask.llm_calls == []
