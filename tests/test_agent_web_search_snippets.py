from app.agent import StudyConciergeAgent


class FakeNet:
    def __init__(self):
        self.calls = []

    def safe_get(self, url, headers=None, params=None, retries=3, timeout=7):
        self.calls.append(("safe_get", url, params, retries))
        return None

    def google_custom_search_raw(self, query, api_key, cx, max_results=5):
        self.calls.append(("google_custom_search_raw", query))
        return [{"title": "T1", "snippet": "s1", "link": "http://a"}]


def test_google_web_search_snippets_test_mode_returns_deterministic():
    a = StudyConciergeAgent(network_client=FakeNet())
    a.cache.clear()
    a.test_mode = True

    res = a.google_web_search_snippets("q")
    assert isinstance(res, list)
    assert len(res) == 2
    assert res[0]["title"] == "Test Result 1"


def test_google_web_search_snippets_handles_network_failure():
    net = FakeNet()
    a = StudyConciergeAgent(network_client=net)
    a.cache.clear()
    a.test_mode = False

    res = a.google_web_search_snippets("q")
    assert res == []
    assert any(c[0] == "safe_get" for c in net.calls)


def test_google_web_search_snippets_403_returns_empty():
    class FakeRes:
        def __init__(self):
            self.status_code = 403

        def json(self):
            return {}

    class FakeNet2(FakeNet):
        def safe_get(self, url, headers=None, params=None, retries=3, timeout=7):
            self.calls.append(("safe_get", url, params, retries))
            return FakeRes()

    net = FakeNet2()
    a = StudyConciergeAgent(network_client=net)
    a.cache.clear()
    a.test_mode = False

    res = a.google_web_search_snippets("q")
    assert res == []


def test_google_web_search_snippets_parses_json_successfully():
    class FakeRes:
        def __init__(self):
            self.status_code = 200

        def json(self):
            return {"items": [{"title": "Hi", "snippet": "Hello", "link": "http://a"}]}

    class FakeNet3(FakeNet):
        def safe_get(self, url, headers=None, params=None, retries=3, timeout=7):
            self.calls.append(("safe_get", url, params, retries))
            return FakeRes()

    net = FakeNet3()
    a = StudyConciergeAgent(network_client=net)
    a.cache.clear()
    a.test_mode = False

    res = a.google_web_search_snippets("q")
    assert isinstance(res, list)
    assert res[0]["title"] == "Hi"
