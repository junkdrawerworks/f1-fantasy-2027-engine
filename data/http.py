"""Polite JSON-over-HTTPS: throttled, retried, standard library only."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "f1-fantasy-engine/1.0"


class FetchError(RuntimeError):
    pass


class JsonClient:
    def __init__(self, base_url: str, *, min_interval_s: float = 0.0, timeout_s: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self._last = 0.0

    def get(self, path: str, params: dict | None = None, *, retries: int = 4):
        """Decoded JSON, or ``None`` on a 404 (how OpenF1 says "no rows")."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        error: Exception | None = None
        for attempt in range(retries):
            wait = self._last + self.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                if exc.code not in (429, 500, 502, 503, 504):
                    raise FetchError(f"{url}: HTTP {exc.code}") from exc
                error = exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                error = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
        raise FetchError(f"{url}: gave up after {retries} tries ({error})")
