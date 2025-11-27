from app.agent import StudyConciergeAgent


def test_is_preferred_tutorial_true_for_known_domain():
    agent = StudyConciergeAgent()
    agent.cache.clear()
    agent.test_mode = True
    assert agent._is_preferred_tutorial("https://realpython.com/some-tutorial") is True
    # subdomain should match
    assert agent._is_preferred_tutorial("https://docs.python.org/3/tutorial/index.html") is True


def test_is_preferred_tutorial_false_for_non_tutorials():
    agent = StudyConciergeAgent()
    agent.cache.clear()
    agent.test_mode = True
    assert agent._is_preferred_tutorial("https://example.com/short") is False
    assert agent._is_preferred_tutorial("https://en.wikipedia.org/wiki/Python") is False
