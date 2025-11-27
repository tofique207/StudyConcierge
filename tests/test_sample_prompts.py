import pytest

from app.agent import MIN_TEXT_WORDS, StudyConciergeAgent


LONG_TEXT = " ".join(["detail"] * (MIN_TEXT_WORDS + 5))
SHORT_TEXT = " ".join(["tiny"] * max(1, MIN_TEXT_WORDS - 10))


@pytest.fixture()
def sample_agent(monkeypatch):
    agent = StudyConciergeAgent(use_google=True)
    monkeypatch.setattr(agent, "_get_cache", lambda *_, **__: None)
    monkeypatch.setattr(agent, "_set_cache", lambda *_, **__: None)
    monkeypatch.setattr(agent, "summarize_text", lambda primary_text, **__: primary_text)
    # deterministic behavior for test mode
    agent.cache.clear()
    agent.test_mode = True
    return agent


def test_sample_prompt_python_returns_direct_summary(monkeypatch, sample_agent):
    prompt = "Python"

    def fake_direct(title: str | None):
        title = title or ""
        if "Python" in title:
            return LONG_TEXT, "https://en.wikipedia.org/wiki/Python_(programming_language)"
        return "", ""

    monkeypatch.setattr(sample_agent, "detect_intent", lambda _: "FACTUAL")
    monkeypatch.setattr(sample_agent, "_resolve_programming_title", lambda *_: "Python (programming language)")
    monkeypatch.setattr(sample_agent, "_direct_wiki_summary", fake_direct)

    result = sample_agent.query(prompt)
    assert result["summary"] == LONG_TEXT
    assert "python" in result["citation"].lower()


def test_sample_prompt_node_returns_direct_summary(monkeypatch, sample_agent):
    prompt = "Node.js internals"

    def fake_direct(title: str | None):
        title = title or ""
        if "Node" in title:
            return LONG_TEXT, "https://nodejs.org/en/docs"
        return "", ""

    monkeypatch.setattr(sample_agent, "detect_intent", lambda _: "FACTUAL")
    monkeypatch.setattr(sample_agent, "_resolve_programming_title", lambda *_: "Node.js")
    monkeypatch.setattr(sample_agent, "_direct_wiki_summary", fake_direct)

    result = sample_agent.query(prompt)
    assert result["summary"] == LONG_TEXT
    assert "nodejs" in result["citation"].lower() or "nodejs" in result["summary"].lower()


def test_sample_prompt_howto_prefers_tutorial_snippets(monkeypatch, sample_agent):
    prompt = "best way to learn python automation"

    monkeypatch.setattr(sample_agent, "detect_intent", lambda _: "HOWTO")
    monkeypatch.setattr(sample_agent, "_resolve_programming_title", lambda *_: None)
    monkeypatch.setattr(sample_agent, "_direct_wiki_summary", lambda *_: ("", ""))
    monkeypatch.setattr(sample_agent, "wikipedia_search_snippet", lambda *_: {"text": "", "citation": "", "title": ""})
    monkeypatch.setattr(sample_agent, "wikipedia_page_summary", lambda *_: {"text": "", "citation": ""})

    # disable fixture test_mode so our monkeypatched searchers are used
    sample_agent.test_mode = False

    def fake_google(_, intent=None):
        return {"text": SHORT_TEXT, "citation": "https://wikipedia.org/short"}

    def fake_duck(_, intent=None):
        return {"text": LONG_TEXT, "citation": "https://realpython.com/how-to"}

    monkeypatch.setattr(sample_agent, "google_search", fake_google)
    monkeypatch.setattr(sample_agent, "duckduckgo_query", fake_duck)

    result = sample_agent.query(prompt)
    assert result["summary"] == LONG_TEXT
    assert "realpython" in result["citation"]


def test_sample_prompt_howto_falls_back_to_wikipedia(monkeypatch, sample_agent):
    prompt = "step by step node.js deployment"

    monkeypatch.setattr(sample_agent, "detect_intent", lambda _: "HOWTO")
    monkeypatch.setattr(sample_agent, "_resolve_programming_title", lambda *_: None)
    monkeypatch.setattr(sample_agent, "_direct_wiki_summary", lambda *_: ("", ""))

    # disable fixture test_mode so our monkeypatched searchers are used
    sample_agent.test_mode = False
    monkeypatch.setattr(sample_agent, "google_search", lambda *_ , **__: {"text": SHORT_TEXT, "citation": "https://example.com/short"})
    monkeypatch.setattr(sample_agent, "duckduckgo_query", lambda *_ , **__: {"text": SHORT_TEXT, "citation": "https://example.org/short"})
    monkeypatch.setattr(
        sample_agent,
        "_fetch_wikipedia_with_fallback",
        lambda *_: (LONG_TEXT, "https://en.wikipedia.org/wiki/Node.js"),
    )

    result = sample_agent.query(prompt)
    assert result["summary"] == LONG_TEXT
    assert "en.wikipedia.org" in result["citation"]

