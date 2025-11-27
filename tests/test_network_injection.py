from app.agent import StudyConciergeAgent


class FakeNetworkClient:
    def __init__(self):
        self.calls = []

    def safe_get(self, url, headers=None, params=None, retries=3, timeout=7):
        self.calls.append(("safe_get", url, params))
        return None

    def google_custom_search_raw(self, query, api_key, cx, max_results=5):
        self.calls.append(("google_custom_search_raw", query, api_key, cx))
        # return stub of items like the real API would
        return [
            {"snippet": "Example snippet text", "link": "https://example.com/ex", "title": "Example"}
        ]

    def duckduckgo_instant_answer_raw(self, query):
        self.calls.append(("duckduckgo_instant_answer_raw", query))
        return {}

    def wikipedia_search_raw(self, query):
        self.calls.append(("wikipedia_search_raw", query))
        return {}

    def wikipedia_page_summary_raw(self, page_title):
        self.calls.append(("wikipedia_page_summary_raw", page_title))
        return {}


def test_injection_uses_custom_network():
    fake_net = FakeNetworkClient()
    agent = StudyConciergeAgent(use_google=True, network_client=fake_net)
    agent.cache.clear()
    # Test-mode: should not call network and should return deterministic list
    agent.test_mode = True

    candidates = agent.google_search_candidates("test injection")
    assert isinstance(candidates, list)
    assert len(candidates) == 2
    assert any(c[0] == "google_custom_search_raw" for c in fake_net.calls) is False

    # Now ensure when NOT in test_mode the network client is used
    agent.test_mode = False
    fake_net.calls.clear()
    # Make fake_net.safe_get return a response-like object for the API call
    class FakeRes:
        def __init__(self, data, status_code=200):
            self._data = data
            self.status_code = status_code

        def json(self):
            return self._data

    def fake_safe_get(url, headers=None, params=None, retries=3, timeout=7):
        fake_net.calls.append(("safe_get", url, params))
        return FakeRes({"items": [{"snippet": "Example snippet text", "link": "https://example.com/ex", "title": "Example"}]}, status_code=200)

    fake_net.safe_get = fake_safe_get

    # This should call our fake network's google_custom_search_raw
    candidates = agent.google_search_candidates("test injection")
    assert any(call[0] == "safe_get" for call in fake_net.calls)
    assert isinstance(candidates, list)


def test_google_candidates_returns_empty_on_network_failure():
    fake_net = FakeNetworkClient()
    agent = StudyConciergeAgent(use_google=True, network_client=fake_net)
    agent.cache.clear()
    agent.test_mode = False

    def fake_safe_get_none(url, headers=None, params=None, retries=3, timeout=7):
        fake_net.calls.append(("safe_get", url, params))
        return None

    fake_net.safe_get = fake_safe_get_none
    candidates = agent.google_search_candidates("test fail")
    assert candidates == []


def test_google_candidates_returns_empty_on_403():
    fake_net = FakeNetworkClient()
    agent = StudyConciergeAgent(use_google=True, network_client=fake_net)
    agent.cache.clear()
    agent.test_mode = False

    class FakeRes:
        def __init__(self, status_code=403):
            self.status_code = status_code

        def json(self):
            return {}

    def fake_safe_get_403(url, headers=None, params=None, retries=3, timeout=7):
        fake_net.calls.append(("safe_get", url, params))
        return FakeRes(403)

    fake_net.safe_get = fake_safe_get_403
    candidates = agent.google_search_candidates("test 403")
    assert candidates == []
