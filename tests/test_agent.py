import importlib
from typing import List

import pytest

from app.agent import MIN_TEXT_WORDS, StudyConciergeAgent


LONG_TEXT = " ".join(["insight"] * (MIN_TEXT_WORDS + 5))
SHORT_TEXT = " ".join(["tiny"] * max(1, MIN_TEXT_WORDS - 10))


@pytest.fixture()
def base_agent(monkeypatch):
    """Provide an agent instance with external side effects stubbed."""
    agent = StudyConciergeAgent(use_google=True)
    monkeypatch.setattr(agent, "_get_cache", lambda *_, **__: None)
    monkeypatch.setattr(agent, "_set_cache", lambda *_, **__: None)
    monkeypatch.setattr(agent, "summarize_text", lambda primary_text, **__: primary_text)
    monkeypatch.setattr(agent, "sanitize", lambda q: q.strip())
    monkeypatch.setattr(agent, "rewrite_query", lambda q: q.strip())
    monkeypatch.setattr(agent, "_resolve_programming_title", lambda _: None)
    monkeypatch.setattr(agent, "_direct_wiki_summary", lambda _: ("", ""))
    # ensure deterministic test behavior: clear cache and enable test mode
    agent.cache.clear()
    agent.test_mode = True
    return agent


def test_detect_intent_howto_starter(base_agent):
    """HOWTO phrasing should trigger HOWTO intent."""
    assert base_agent.detect_intent("How to build a bot") == "HOWTO"


def test_detect_intent_factual_starter(base_agent):
    """Definition-style questions should stay FACTUAL."""
    assert base_agent.detect_intent("What is a monad") == "FACTUAL"


def test_detect_intent_short_programming_token(base_agent):
    """Short programming tokens default to FACTUAL."""
    assert base_agent.detect_intent("C++") == "FACTUAL"


def test_tfidf_extract_prioritizes_action_sentences(monkeypatch):
    """Actionable HOWTO sentences should outrank short filler."""
    agent_module = importlib.import_module("app.agent")
    monkeypatch.setattr(agent_module, "SKLEARN_OK", False)
    agent = StudyConciergeAgent()
    agent.cache.clear()
    agent.test_mode = True
    sentences: List[str] = [
        "Install the package using pip to begin.",
        "Short one.",
        "Practice by building multiple demo projects.",
        "Document the lessons learned."
    ]
    idxs, selected = agent.tfidf_extract(sentences, top_k=2, query="install package", intent="HOWTO")
    top_sentences = [sentences[i] for i in idxs]
    assert "Install the package" in top_sentences[0]
    assert any("Practice" in s for s in selected)
    assert "Short one." not in selected


def test_query_howto_uses_howto_flow(monkeypatch, base_agent):
    """HOWTO intent should call the HOWTO retrieval path."""
    long_text = LONG_TEXT
    monkeypatch.setattr(base_agent, "detect_intent", lambda _: "HOWTO")

    called = {}

    def fake_howto(rewritten):
        called["used"] = True
        return long_text, "https://realpython.com/tutorial", "", ""

    monkeypatch.setattr(base_agent, "_retrieve_howto_content", fake_howto)

    result = base_agent.query("how to deploy services")
    assert called.get("used")
    assert result["summary"] == long_text
    assert result["citation"] == "https://realpython.com/tutorial"


def test_query_wikipedia_fallback(monkeypatch, base_agent):
    """FACTUAL intent should fall back to Wikipedia content."""
    monkeypatch.setattr(base_agent, "detect_intent", lambda _: "FACTUAL")
    monkeypatch.setattr(
        base_agent,
        "_fetch_wikipedia_with_fallback",
        lambda _: (LONG_TEXT, "https://en.wikipedia.org/wiki/Test"),
    )

    result = base_agent.query("what is test coverage")
    assert "en.wikipedia.org/wiki/Test" in result["citation"]
    assert result["summary"] == LONG_TEXT


def test_query_returns_no_info_when_all_sources_short(monkeypatch, base_agent):
    """Query should return a polite message when nothing usable exists."""
    monkeypatch.setattr(base_agent, "detect_intent", lambda _: "FACTUAL")
    monkeypatch.setattr(base_agent, "_fetch_wikipedia_with_fallback", lambda _: ("", ""))
    monkeypatch.setattr(
        base_agent,
        "_retrieve_factual_content",
        lambda *_: ("", "", "", ""),
    )

    result = base_agent.query("define xyzzy")
    assert result["summary"].startswith("No information found")
    assert result["citation"] == ""


def test_query_uses_google_fallback(monkeypatch, base_agent):
    """Google snippets should be used when Wikipedia lacks content."""
    monkeypatch.setattr(base_agent, "detect_intent", lambda _: "FACTUAL")
    monkeypatch.setattr(base_agent, "_fetch_wikipedia_with_fallback", lambda _: ("", ""))
    called = {}

    def fake_google(_, intent=None):
        called["google"] = True
        return {"text": LONG_TEXT, "citation": "https://docs.python.org/tutorial"}

    monkeypatch.setattr(base_agent, "google_search", fake_google)
    monkeypatch.setattr(base_agent, "duckduckgo_query", lambda *_: {"text": "", "citation": ""})

    result = base_agent.query("what is fallback logic")
    assert called.get("google")
    assert result["summary"] == LONG_TEXT
    assert result["citation"] == "https://docs.python.org/tutorial"


def test_query_uses_duckduckgo_fallback(monkeypatch):
    """DuckDuckGo fallback fills gaps when Google is disabled."""
    agent = StudyConciergeAgent(use_google=False)
    agent.cache.clear()
    agent.test_mode = True
    monkeypatch.setattr(agent, "_get_cache", lambda *_, **__: None)
    monkeypatch.setattr(agent, "_set_cache", lambda *_, **__: None)
    monkeypatch.setattr(agent, "summarize_text", lambda primary_text, **__: primary_text)
    monkeypatch.setattr(agent, "sanitize", lambda q: q.strip())
    monkeypatch.setattr(agent, "rewrite_query", lambda q: q.strip())
    monkeypatch.setattr(agent, "_resolve_programming_title", lambda _: None)
    monkeypatch.setattr(agent, "_direct_wiki_summary", lambda _: ("", ""))
    monkeypatch.setattr(agent, "detect_intent", lambda _: "FACTUAL")
    monkeypatch.setattr(agent, "_fetch_wikipedia_with_fallback", lambda _: ("", ""))
    monkeypatch.setattr(
        agent,
        "duckduckgo_query",
        lambda *_, **__: {"text": LONG_TEXT, "citation": "https://learnpython.org"},
    )

    result = agent.query("what is distributed cache")
    assert result["summary"] == LONG_TEXT
    assert result["citation"] == "https://learnpython.org"


def test_query_ignores_short_snippets(monkeypatch, base_agent):
    """Short snippets should be ignored in favor of longer content."""
    monkeypatch.setattr(base_agent, "detect_intent", lambda _: "FACTUAL")
    monkeypatch.setattr(base_agent, "_fetch_wikipedia_with_fallback", lambda _: ("", ""))

    called = {}

    def fake_google(_, intent=None):
        called["google"] = True
        return {"text": SHORT_TEXT, "citation": "https://docs.python.org/short"}

    monkeypatch.setattr(base_agent, "google_search", fake_google)
    monkeypatch.setattr(
        base_agent,
        "duckduckgo_query",
        lambda *_, **__: {"text": LONG_TEXT, "citation": "https://learnpython.org/full"},
    )

    result = base_agent.query("what is snippet threshold")
    assert called.get("google")
    assert result["summary"] == LONG_TEXT
    assert result["citation"] == "https://learnpython.org/full"


def test_tfidf_extract_query_terms_boost(monkeypatch):
    """Sentences covering query keywords should get boosted ranks."""
    agent_module = importlib.import_module("app.agent")
    monkeypatch.setattr(agent_module, "SKLEARN_OK", False)
    agent = StudyConciergeAgent()
    agent.cache.clear()
    agent.test_mode = True
    sentences = [
        "This sentence is generic and offers little detail.",
        "This sentence mentions python and keyword alignment.",
    ]

    idxs, selected = agent.tfidf_extract(
        sentences,
        top_k=1,
        query="python keyword",
        intent="FACTUAL",
    )

    assert idxs == [1]
    assert selected[0] == sentences[1]

