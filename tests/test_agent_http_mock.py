import json
from urllib.parse import urlparse

import pytest

import requests
from app.agent import StudyConciergeAgent
from unittest.mock import patch


class FakeResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code

    def json(self):
        return self._data


def test_query_with_mocked_http(monkeypatch):
    """Patch requests.get to return canned JSONs for Google, DuckDuckGo, and Wikipedia

    This test asserts that `StudyConciergeAgent.query()` consumes those responses
    correctly and returns a summary/citation based on the mocked content.
    """

    calls = []
    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append((url, params))
        # Identify the endpoint by the URL hostname and path
        parsed = urlparse(url)
        host = parsed.hostname or ""
        path = parsed.path or ""

        # Google Custom Search endpoint
        if host.endswith("googleapis.com") and "customsearch" in path:
            # Simulate items similar to the real API
            data = {
                "items": [
                    {"snippet": "Google tutorial steps: Install Flask; Create app; Run server", "link": "https://realpython.com/tutorial", "title": "Tutorial"}
                ]
            }
            return FakeResponse(data)

        # DuckDuckGo
        if host.endswith("api.duckduckgo.com"):
            data = {
                "AbstractText": "DuckDuckGo tutorial: Install; Create API; Run",
                "AbstractURL": "https://duck.example/tutorial",
                "Heading": "Duck Tutorial",
                "RelatedTopics": []
            }
            return FakeResponse(data)

        # Wikipedia search
        if host.endswith("en.wikipedia.org") and "/w/api.php" in path:
            data = {"query": {"search": [{"title": "Python (programming language)", "snippet": "Python is a programming language"}]}}
            return FakeResponse(data)

        # Wikipedia summary endpoint
        if host.endswith("en.wikipedia.org") and "/api/rest_v1/page/summary/" in path:
            data = {"extract": "Python is an interpreted programming language.", "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Python_(programming_language)"}}}
            return FakeResponse(data)

        # Unknown endpoint: return 404-like
        return FakeResponse({}, status_code=404)

    # Apply patch to requests.get so that the Requests-based network client uses our fake
    with patch("requests.get", new=fake_get):
        # Ensure the agent thinks Google API is configured so it attempts the call
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CX", "test-cx")
        import app.agent as agent_module
        monkeypatch.setattr(agent_module, "GOOGLE_API_KEY", "test-key")
        monkeypatch.setattr(agent_module, "GOOGLE_CX", "test-cx")
        agent = StudyConciergeAgent(use_google=True)
        # make deterministic: clear cache, let tests control network
        agent.cache.clear()
        agent.test_mode = False
        # summarize_text short-circuit to be deterministic
        agent.summarize_text = lambda primary_text, **__: primary_text

        # Directly fetch google candidates and call the main query; it should route to tutorials via Google
        candidates = agent.google_search_candidates("create flask rest api step by step", intent="HOWTO", max_results=6)
        # ensure google call happened
        assert any("googleapis.com" in (c[0] or "") for c in calls)
        assert isinstance(candidates, list)
        res = agent.query("create flask rest api step by step")

    assert isinstance(res, dict)
    assert "mock" not in res["citation"], "This test uses mocked live JSON and should not return mock citations"
    assert "realpython" in res["citation"] or "realpython" in res["summary"]
    assert "Install Flask" in res["summary"] or "Install" in res["summary"]
    # ensure we called requests.get for google apis
    assert any("googleapis.com" in (c[0] or "") for c in calls)


# Additional sanity: ensure the DuckDuckGo-only path is functional when Google is not used.
def test_duckduckgo_path_with_mocked_http(monkeypatch):
    calls = []
    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append((url, params))
        parsed = urlparse(url)
        host = parsed.hostname or ""
        path = parsed.path or ""
        if host.endswith("api.duckduckgo.com"):
            data = {
                # Make this sufficiently long to pass the MIN_TEXT_WORDS threshold
                "AbstractText": "Install " * 100,
                "AbstractURL": "https://duck.example/tutorial",
                "Heading": "Duck Tutorial",
                "RelatedTopics": []
            }
            return FakeResponse(data)
        return FakeResponse({}, status_code=404)

    with patch("requests.get", new=fake_get):
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CX", "test-cx")
        import app.agent as agent_module
        monkeypatch.setattr(agent_module, "GOOGLE_API_KEY", "test-key")
        monkeypatch.setattr(agent_module, "GOOGLE_CX", "test-cx")

        agent = StudyConciergeAgent(use_google=False)
        agent.cache.clear()
        agent.test_mode = False
        agent.summarize_text = lambda primary_text, **__: primary_text

        res = agent.query("create flask rest api step by step")
    assert "DuckDuckGo" not in res["citation"]  # we return abstract url or text
    assert "Install" in res["summary"] or "Create" in res["summary"]
    assert any("api.duckduckgo.com" in (c[0] or "") for c in calls)

def test_safe_get_and_query_returns_mocked_html(monkeypatch):
    """Mock a plain HTML response from a URL and verify safe_get returns it and agent uses it."""
    # Create a real requests.Response with HTML content
    def fake_get_html(url, headers=None, params=None, timeout=None):
        res = requests.Response()
        res.status_code = 200
        html_body = "<html>" + ("test content " * 200) + "</html>"
        res._content = html_body.encode("utf-8")
        res.headers = {"Content-Type": "text/html; charset=utf-8"}
        return res

    with patch("requests.get", new=fake_get_html):
        agent = StudyConciergeAgent(use_google=False)
        agent.cache.clear()
        agent.test_mode = False
        # Safe get via agent.network
        res = agent.network.safe_get("https://example.com/", timeout=1)
        assert res is not None
        assert res.status_code == 200
        assert "test content" in res.text

        # Verify agent.query uses snippets from ddg or wiki; we'll patch ddg to ensure it is used
        monkeypatch.setattr(agent, "duckduckgo_query", lambda *_ , **__: {"text": "test content text that is long " * 40, "citation": "https://duck.example"})
        result = agent.query("what is a test")
        assert "test content" in result["summary"] or "test content" in result["citation"]
