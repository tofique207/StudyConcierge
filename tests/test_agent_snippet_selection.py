from app.agent import StudyConciergeAgent, MIN_TEXT_WORDS


def build_text(words):
    return "word " * words


def test_filter_short_snippets_and_prefer_tutorial_domain():
    agent = StudyConciergeAgent()
    agent.cache.clear()
    agent.test_mode = False

    short = build_text(MIN_TEXT_WORDS - 10).strip()
    long_non_tutorial = build_text(MIN_TEXT_WORDS + 5).strip()
    long_tutorial = build_text(MIN_TEXT_WORDS + 5).strip()

    candidates = [
        {"text": short, "citation": "https://example.com/short", "domain": "example.com", "title": "Short"},
        {"text": long_non_tutorial, "citation": "https://en.wikipedia.org/wiki/Article", "domain": "en.wikipedia.org", "title": "Wiki"},
        {"text": long_tutorial, "citation": "https://realpython.com/tutorial", "domain": "realpython.com", "title": "RealPython"},
    ]

    best = agent._extract_best_snippet(candidates, intent="HOWTO")
    assert best and "realpython" in best["citation"].lower()


def test_test_mode_returns_longest_valid_snippet():
    agent = StudyConciergeAgent()
    agent.cache.clear()
    agent.test_mode = True

    # Two valid lengths: second is longer
    long1 = "a " * (MIN_TEXT_WORDS + 1)
    long2 = "b " * (MIN_TEXT_WORDS + 10)

    candidates = [
        {"text": long1, "citation": "https://example.com/1", "domain": "example.com"},
        {"text": long2, "citation": "https://example.com/2", "domain": "example.com"},
    ]

    best = agent._extract_best_snippet(candidates, intent="HOWTO")
    assert best["citation"] == "https://example.com/2"


def test_ignore_all_short_snippets_returns_none():
    agent = StudyConciergeAgent()
    agent.cache.clear()
    agent.test_mode = False

    short1 = "a " * (MIN_TEXT_WORDS - 1)
    short2 = "b " * (MIN_TEXT_WORDS - 2)

    candidates = [
        {"text": short1, "citation": "https://example.com/1", "domain": "example.com"},
        {"text": short2, "citation": "https://example.com/2", "domain": "example.com"},
    ]

    best = agent._extract_best_snippet(candidates, intent="HOWTO")
    assert best is None
