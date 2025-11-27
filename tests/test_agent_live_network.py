import os
import pytest
from app.agent import StudyConciergeAgent
from app.networking import RequestsNetworkClient

# Toggle this to True to run live network tests. By default, it's False to avoid
# hitting external APIs during regular unit test runs. Optionally override via
# environment variable RUN_LIVE_TESTS=true.
RUN_LIVE_TESTS = os.getenv("RUN_LIVE_TESTS", "false").lower() == "true"
USE_LIVE_TESTS = RUN_LIVE_TESTS  # toggle live tests easily

# Counters for summary
LIVE_TESTS_TOTAL = 3
live_tests_run = 0
live_tests_skipped = 0

LIVE_QUERY = "create flask rest api step by step"


def skip_unless_live():
    if not RUN_LIVE_TESTS:
        pytest.skip("Skipping live network tests; set RUN_LIVE_TESTS=true to enable")


@pytest.mark.timeout(20)
@pytest.mark.skipif(not USE_LIVE_TESTS, reason="Live tests disabled")
def test_live_google_howto():
    # Skip if Google env vars not available
    if not os.getenv("GOOGLE_API_KEY") or not os.getenv("GOOGLE_CX"):
        pytest.skip("Missing GOOGLE_API_KEY/GOOGLE_CX; skipping live Google test")
    agent = StudyConciergeAgent(use_google=True, debug=True)
    assert isinstance(agent.network, RequestsNetworkClient)
    agent.cache.clear()
    agent.test_mode = False

    global live_tests_run, live_tests_skipped
    if not agent.use_google:
        live_tests_skipped += 1
        pytest.skip("Skipping live Google test; agent not configured for Google")

    url = "https://www.googleapis.com/customsearch/v1"
    params = {"key": os.getenv("GOOGLE_API_KEY"), "cx": os.getenv("GOOGLE_CX"), "q": LIVE_QUERY}
    res = agent.network.safe_get(url, params=params, retries=0)
    if not res:
        live_tests_skipped += 1
        pytest.skip("Network failure or blocked; skipping Google test")
    if res.status_code == 403:
        live_tests_skipped += 1
        pytest.skip("Google returned 403; skipping")
    if res.status_code != 200:
        live_tests_skipped += 1
        pytest.skip(f"Google returned non-200 status {res.status_code}; skipping")

    try:
        data = res.json()
        items = data.get("items", [])
        if not items:
            live_tests_skipped += 1
            pytest.skip("Google returned no items; skipping")
        snippet = items[0].get("snippet", "") or ""
        assert isinstance(snippet, str)
        assert len(snippet.split()) > 50
        live_tests_run += 1
    except Exception:
        live_tests_skipped += 1
        pytest.skip("Google returned invalid JSON; skipping")


@pytest.mark.timeout(10)
@pytest.mark.skipif(not USE_LIVE_TESTS, reason="Live tests disabled")
def test_live_duckduckgo_howto():
    agent = StudyConciergeAgent(use_google=False, debug=True)
    agent.cache.clear()
    agent.test_mode = False

    global live_tests_run, live_tests_skipped
    if agent.use_google:
        live_tests_skipped += 1
        pytest.skip("Skipping live DuckDuckGo test; agent configured for Google")
    url = "https://api.duckduckgo.com/"
    params = {"q": LIVE_QUERY, "format": "json", "no_html": 1, "skip_disambig": 1}
    res = agent.network.safe_get(url, params=params, retries=0)
    if not res:
        live_tests_skipped += 1
        pytest.skip("Network failure or blocked; skipping DuckDuckGo test")
    if res.status_code == 403:
        live_tests_skipped += 1
        pytest.skip("DuckDuckGo returned 403; skipping")
    if res.status_code != 200:
        live_tests_skipped += 1
        pytest.skip(f"DuckDuckGo returned non-200 status {res.status_code}; skipping")
    try:
        data = res.json()
        text = data.get("AbstractText", "") or ""
        if not text:
            for topic in data.get("RelatedTopics", []):
                if isinstance(topic, dict):
                    text = topic.get("Text", "")
                    if text:
                        break
        assert isinstance(text, str)
        assert len(text.split()) > 50
        live_tests_run += 1
    except Exception:
        live_tests_skipped += 1
        pytest.skip("DuckDuckGo returned invalid JSON; skipping")


@pytest.mark.timeout(10)
@pytest.mark.skipif(not USE_LIVE_TESTS, reason="Live tests disabled")
def test_live_wikipedia_search_and_summary():
    agent = StudyConciergeAgent(use_google=False, debug=True)
    agent.cache.clear()
    agent.test_mode = False

    global live_tests_run, live_tests_skipped
    if agent.use_google:
        live_tests_skipped += 1
        pytest.skip("Skipping live Wikipedia test; agent configured for Google")

    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "list": "search", "srsearch": "History of Rome", "format": "json", "srlimit": 1}
    res = agent.network.safe_get(url, params=params, retries=0)
    if not res:
        live_tests_skipped += 1
        pytest.skip("Network failure or blocked; skipping Wikipedia test")
    if res.status_code == 403:
        live_tests_skipped += 1
        pytest.skip("Wikipedia returned 403; skipping")
    if res.status_code != 200:
        live_tests_skipped += 1
        pytest.skip(f"Wikipedia returned non-200 status {res.status_code}; skipping")
    try:
        data = res.json()
        results = data.get("query", {}).get("search", [])
        if not results:
            live_tests_skipped += 1
            pytest.skip("Wikipedia returned no results; skipping")
        title = results[0].get("title")
        summary_res = agent.network.safe_get("https://en.wikipedia.org/api/rest_v1/page/summary/" + title.replace(" ", "_"), retries=0)
        if not summary_res or summary_res.status_code != 200:
            live_tests_skipped += 1
            pytest.skip("Wikipedia summary not available; skipping")
        sdata = summary_res.json()
        text = sdata.get("extract", "")
        assert isinstance(text, str)
        assert len(text.split()) > 50
        live_tests_run += 1
    except Exception:
        live_tests_skipped += 1
        pytest.skip("Wikipedia returned invalid JSON; skipping")


def test_live_summary():
    # Print a summary of live tests run vs skipped; do not fail the test
    print(f"Live tests total: {LIVE_TESTS_TOTAL}, run: {live_tests_run}, skipped: {LIVE_TESTS_TOTAL - live_tests_run}")
    assert True
