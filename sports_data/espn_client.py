import logging
import threading
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)


class ESPNResponseError(ValueError):
    """Raised when ESPN returns valid JSON that is not an object."""


class ESPNClient:
    """Bounded-retry HTTP client returning ESPN JSON objects."""

    RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

    def __init__(
        self,
        timeout: float = 15,
        max_retries: int = 2,
        backoff_factor: float = 0.5,
        request_interval: float = 0.0,
        session: requests.Session | None = None,
    ):
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if backoff_factor < 0 or request_interval < 0:
            raise ValueError("backoff_factor and request_interval cannot be negative")

        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.request_interval = request_interval
        self.session = session if session is not None else requests.Session()
        self._last_request_at = 0.0
        self._request_lock = threading.Lock()

    def get(self, url: str) -> dict[str, Any]:
        """Return a JSON object; raise on HTTP, transport, or response errors."""
        for attempt in range(self.max_retries + 1):
            self._respect_request_interval()
            try:
                response = self.session.get(url, timeout=self.timeout)
            except requests.exceptions.RequestException as exc:
                if attempt >= self.max_retries or not self._is_retryable_exception(exc):
                    logger.error("Request failed for %s: %s", url, exc)
                    raise
                self._wait_before_retry(attempt)
                continue

            if (
                response.status_code in self.RETRYABLE_STATUS_CODES
                and attempt < self.max_retries
            ):
                logger.warning(
                    "Retryable ESPN HTTP status %s for %s (attempt %s/%s)",
                    response.status_code,
                    url,
                    attempt + 1,
                    self.max_retries + 1,
                )
                self._wait_before_retry(attempt)
                continue

            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ESPNResponseError(
                    f"Expected a JSON object from {url}, got {type(payload).__name__}"
                )
            logger.debug("Fetched %s (%d bytes)", url, len(response.content))
            return payload

        raise RuntimeError("ESPN request retry loop exited unexpectedly")

    def _respect_request_interval(self) -> None:
        if self.request_interval == 0:
            return
        with self._request_lock:
            elapsed = time.monotonic() - self._last_request_at
            remaining = self.request_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
            self._last_request_at = time.monotonic()

    def _wait_before_retry(self, attempt: int) -> None:
        delay = self.backoff_factor * (2**attempt)
        if delay > 0:
            time.sleep(delay)

    @classmethod
    def _is_retryable_exception(cls, exc: requests.exceptions.RequestException) -> bool:
        if isinstance(exc, requests.exceptions.HTTPError):
            response = exc.response
            return (
                response is not None
                and response.status_code in cls.RETRYABLE_STATUS_CODES
            )
        return isinstance(
            exc,
            (requests.exceptions.Timeout, requests.exceptions.ConnectionError),
        )
