from app.agent import StudyConciergeAgent


class ErroringNetworkClient:
    """A network client that raises if any network call is attempted.

    Used to assert that no network calls are made while the agent operates in
    `test_mode` (all responses should come from `_mock_*` attributes).
    """

    def __getattr__(self, name):
        def _raise(*args, **kwargs):
            raise RuntimeError(f"Network method called in test_mode: {name}")
        return _raise


def test_howto_test_mode_prefers_tutorial_snippet():
    fake_net = ErroringNetworkClient()
    agent = StudyConciergeAgent(use_google=True, network_client=fake_net)
    agent.test_mode = True

    # Put a tutorial snippet in place; ensure Q&A and Wiki set too to prove priority
    agent._mock_tutorial_snip = "1. Install. 2. Create app. 3. Run server"
    agent._mock_qna_snip = "Q: How to? A: Install, run"
    agent._mock_wiki_snip = "Wikipedia fallback text"

    # Clear cache
    agent.cache.clear()

    res = agent.query("create flask rest api step by step")

    assert res["citation"] == "mock:tutorial"
    assert "Install" in res["summary"]


def test_howto_test_mode_fallbacks_to_qna():
    fake_net = ErroringNetworkClient()
    agent = StudyConciergeAgent(use_google=True, network_client=fake_net)
    agent.test_mode = True

    # Tutorial missing; expect QnA to be chosen
    agent._mock_tutorial_snip = None
    agent._mock_qna_snip = "Install Flask; Create endpoints; Run server"
    agent._mock_wiki_snip = "Wikipedia fallback text"

    agent.cache.clear()

    res = agent.query("create flask rest api step by step")
    assert res["citation"] == "mock:qna"
    assert "Install Flask" in res["summary"]


def test_howto_test_mode_fallbacks_to_wiki_if_others_missing():
    fake_net = ErroringNetworkClient()
    agent = StudyConciergeAgent(use_google=True, network_client=fake_net)
    agent.test_mode = True

    agent._mock_tutorial_snip = None
    agent._mock_qna_snip = None
    agent._mock_google_snip = None
    agent._mock_ddg_snip = None
    agent._mock_wiki_snip = "Wikipedia fallback mock text"

    agent.cache.clear()

    res = agent.query("create flask rest api step by step")
    assert res["citation"] == "mock:wikipedia"
    assert "Wikipedia fallback" in res["summary"]
