# StudyConciergeAgent

StudyConciergeAgent is a compact Python agent for short, focused study and how-to queries. The agent uses a rule-based classifier to detect programming HOWTO intent, prioritizes tutorial-style sources, and synthesizes short, extractive summaries from multiple sources (Google Custom Search, DuckDuckGo Instant Answer, and Wikipedia).

Key goals:
- Clear, deterministic behavior for unit testing (via `test_mode`)
- Clean separation of networking logic (NetworkClientInterface) from the agent's classification/summarization/step-extraction logic
- Priority routing for tutorials → Q&A → Wikipedia for practical HOWTO queries

## Features
- Rule-based programming HOWTO classifier and intent detection
- Prioritized retrieval flow for HOWTO and FACTUAL queries
- Hybrid extractive summarization (TF-IDF with TextRank fallback)
- Deterministic `test_mode` for fast unit tests (no network calls)
- Network client abstraction (injectable) for easy testing and isolation

## Design & Architecture (short)
- `app/agent.py`: Main agent logic — classification, routing, summarization, and step extraction. It accepts a `network_client` implementing the `NetworkClientInterface`.
- `app/networking.py`: Network client interface and `RequestsNetworkClient` default implementation (isolates network logic and retries).
- `tests/`: Unit and integration tests that exercise deterministic behavior and validate injection.

## Setup
Prerequisites (recommended): Python 3.11+ and a virtual environment.

1) Create and activate a virtualenv (Windows PowerShell):

```powershell
python -m venv venv; & venv/Scripts/Activate.ps1
```

2) Install the dependencies:

```powershell
pip install -r requirements.txt
```

3) Optional — configure live Google Custom Search (for live tests or demo):

```powershell
$env:GOOGLE_API_KEY = "<your_key>"
$env:GOOGLE_CX = "<your_cx>"
```

Note: The tests and the agent include `test_mode` and `NO_API_MODE` options to prevent accidental network calls.

## Running tests

- Deterministic unit tests (no network):

```powershell
& venv/Scripts/Activate.ps1
python -m pytest -q tests/test_agent_testmode.py
```

- Full deterministic test suite (skips live network tests by default):

```powershell
python -m pytest -q tests/final_test_suite.py
```

## Live network tests

By default, live-network tests are skipped to avoid external API usage. To enable live tests:

```powershell
$env:RUN_LIVE_TESTS = 'true'
$env:GOOGLE_API_KEY = '<your_key>'
$env:GOOGLE_CX = '<your_cx>'
python -m pytest -q tests/test_agent_live_network.py
```

Note: Live tests require network access and valid API keys; use with care in CI.

## Network client & testing modes
- `network_client`: The agent accepts an instance implementing `NetworkClientInterface` (from `app/networking.py`). Provide a lightweight fake for unit tests to capture and assert network interactions.
- `test_mode`: When `True`, the agent uses `_mock_*` snippets and bypasses all network interactions for deterministic unit tests.
- `NO_API_MODE`: When `True`, the agent refuses to make network calls even if `use_google=True`, suitable for offline runs.

## Example (interactive)

```python
from app.agent import StudyConciergeAgent

agent = StudyConciergeAgent(use_google=False, debug=True)
agent.test_mode = True
agent.cache.clear()
res = agent.query("create flask rest api step by step")
print(res["summary"])
print(res["citation"])
```
