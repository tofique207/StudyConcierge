import time
import random
import logging
from typing import Optional, List, Dict

try:
    import requests
except Exception:
    requests = None  # will fail if used but allow import for tests

# Default user-agent used for requests if not otherwise passed
DEFAULT_USER_AGENT = "StudyConciergeAgent/1.0 (python requests)"

logger = logging.getLogger("StudyConciergeNetwork")
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("[Network] %(levelname)s %(message)s"))
    logger.addHandler(ch)
logger.setLevel(logging.INFO)


class NetworkClientInterface:
    """Interface describing network client behaviors expected by StudyConciergeAgent.

    Implementations must be lightweight wrappers around HTTP APIs and JSON parsing.
    The agent should own heuristics and ranking; the network client only fetches
    data and returns parsed JSON or small structured payloads.
    """

    def safe_get(self, url: str, headers: Optional[dict] = None, params: Optional[dict] = None,
                 retries: int = 3, timeout: int = 7):
        raise NotImplementedError()

    def google_custom_search_raw(self, query: str, api_key: Optional[str], cx: Optional[str], max_results: int = 5) -> List[dict]:
        raise NotImplementedError()

    def duckduckgo_instant_answer_raw(self, query: str) -> dict:
        raise NotImplementedError()

    def wikipedia_search_raw(self, query: str) -> dict:
        raise NotImplementedError()

    def wikipedia_page_summary_raw(self, page_title: str) -> dict:
        raise NotImplementedError()


class RequestsNetworkClient(NetworkClientInterface):
    """Default network client implementation using requests.

    This implementation keeps calls small and returns raw JSON responses for the
    agent to process. It also provides a resilient backoff-based `safe_get` for
    robustness.
    """

    def __init__(self, default_user_agent: str = DEFAULT_USER_AGENT):
        self.default_user_agent = default_user_agent

    def safe_get(self, url: str, headers: Optional[dict] = None, params: Optional[dict] = None,
                 retries: int = 3, timeout: int = 7):
        if not requests:
            raise RuntimeError("requests is not available in this environment")
        headers = headers or {"User-Agent": self.default_user_agent}
        retry_statuses = {429, 500, 502, 503, 504, 403}
        for attempt in range(retries + 1):
            try:
                res = requests.get(url, headers=headers, params=params, timeout=timeout)
                if not res:
                    time.sleep(0.5 + random.random())
                    continue
                if res.status_code in (200, 404):
                    return res
                if res.status_code in retry_statuses:
                    backoff = (2 ** attempt) + random.random()
                    logger.debug("Got %s for %s; backoff %s", res.status_code, url, backoff)
                    time.sleep(backoff)
                    continue
                time.sleep(0.5 + random.random())
                continue
            except Exception as e:
                backoff = (2 ** attempt) + random.random()
                logger.debug("HTTP error %s; backoff %s", e, backoff)
                time.sleep(backoff)
                continue
        logger.debug("safe_get failed for %s", url)
        return None

    def _safe_json(self, res):
        try:
            return res.json()
        except Exception:
            return {}

    def google_custom_search_raw(self, query: str, api_key: Optional[str], cx: Optional[str], max_results: int = 5) -> List[dict]:
        if not api_key or not cx:
            return []
        url = "https://www.googleapis.com/customsearch/v1"
        params = {"key": api_key, "cx": cx, "q": query}
        res = self.safe_get(url, params=params)
        if not res or res.status_code != 200:
            return []
        data = self._safe_json(res)
        return data.get("items", [])[:max_results]

    def duckduckgo_instant_answer_raw(self, query: str) -> dict:
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
        res = self.safe_get(url, params=params)
        if not res or res.status_code != 200:
            return {}
        return self._safe_json(res)

    def wikipedia_search_raw(self, query: str) -> dict:
        url = "https://en.wikipedia.org/w/api.php"
        params = {"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": 5}
        res = self.safe_get(url, params=params)
        if not res or res.status_code != 200:
            return {}
        return self._safe_json(res)

    def wikipedia_page_summary_raw(self, page_title: str) -> dict:
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + page_title.replace(" ", "_")
        headers = {"User-Agent": self.default_user_agent}
        res = self.safe_get(url, headers=headers)
        if not res or res.status_code != 200:
            return {}
        return self._safe_json(res)
