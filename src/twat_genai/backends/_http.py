# this_file: src/twat_genai/backends/_http.py
"""HTTP for backends: writes are sent once, reads are tried at most three times.

Error messages carry the host and path only, because query strings can hold secrets.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Any

import httpx
from loguru import logger

from twat_genai.backends.base import BackendError

READ_ATTEMPTS = 3
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
WRITE_TIMEOUT = 300.0
READ_TIMEOUT = 60.0
ERROR_CHARS = 500
MAYBE_ACCEPTED = "The job may have been accepted: check your account before submitting it again"


def new_client(timeout: float) -> httpx.Client:
    """Create a client. Tests replace this function to stay offline."""
    return httpx.Client(timeout=timeout, follow_redirects=True)


def sleep(seconds: float) -> None:
    """Pause between reads. Tests replace this function to stay fast."""
    time.sleep(seconds)


def _place(url: str) -> str:
    parsed = httpx.URL(url)
    return f"{parsed.host}{parsed.path}"


def _check(response: httpx.Response, url: str) -> None:
    if response.is_success:
        return
    with suppress(httpx.HTTPError):
        response.read()
        detail = response.text.strip()[:ERROR_CHARS]
        msg = f"{_place(url)} answered HTTP {response.status_code}: {detail or response.reason_phrase}"
        raise BackendError(msg)
    msg = f"{_place(url)} answered HTTP {response.status_code}"
    raise BackendError(msg)


def parse_json(response: httpx.Response) -> dict[str, Any]:
    """Return the response's JSON object, or raise a readable error."""
    try:
        value = response.json()
    except ValueError:
        value = None
    if not isinstance(value, dict):
        msg = f"{response.request.url.host} did not return a JSON object"
        raise BackendError(msg)
    return value


def post(url: str, *, headers: Mapping[str, str], timeout: float = WRITE_TIMEOUT, **kwargs: Any) -> httpx.Response:
    """POST exactly once. Pass ``json=``, or ``data=`` and ``files=``, as for httpx."""
    try:
        logger.debug(f"POST {_place(url)}")
        with new_client(timeout) as client:
            # A redirected POST would be a second submission.
            response = client.post(url, headers=dict(headers), follow_redirects=False, **kwargs)
    except (httpx.InvalidURL, httpx.UnsupportedProtocol) as err:
        msg = f"Invalid endpoint URL ({err}); nothing was submitted"
        raise BackendError(msg) from err
    except (httpx.ConnectError, httpx.ConnectTimeout) as err:
        msg = f"Cannot connect to {_place(url)}; nothing was submitted"
        raise BackendError(msg) from err
    except httpx.HTTPError as err:
        msg = f"No answer from {_place(url)} ({type(err).__name__}). {MAYBE_ACCEPTED}"
        raise BackendError(msg) from err
    try:
        _check(response, url)
    except BackendError as err:
        if response.is_server_error:
            msg = f"{err}\n{MAYBE_ACCEPTED}"
            raise BackendError(msg) from err
        raise
    return response


def read[T](
    url: str,
    use: Callable[[httpx.Response], T],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = READ_TIMEOUT,
) -> T:
    """GET ``url`` and return ``use(response)``, retrying temporary failures.

    The response is streamed, so ``use`` can write a large body straight to disk.
    A failure inside ``use`` while reading the body restarts the request.
    """
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            with new_client(timeout) as client, client.stream("GET", url, headers=dict(headers or {})) as response:
                if response.status_code not in RETRY_STATUSES or attempt == READ_ATTEMPTS:
                    _check(response, url)
                    return use(response)
                problem = f"HTTP {response.status_code}"
        except httpx.HTTPError as err:
            problem = type(err).__name__
            if attempt == READ_ATTEMPTS:
                msg = f"Cannot read {_place(url)} after {READ_ATTEMPTS} attempts ({problem})"
                raise BackendError(msg) from err
        except httpx.InvalidURL as err:
            msg = "The provider or caller supplied an invalid URL"
            raise BackendError(msg) from err
        logger.debug(f"GET {_place(url)}: {problem}, attempt {attempt}")
        sleep(2.0**attempt)
    raise AssertionError  # the last attempt always returns or raises


def get_json(url: str, *, headers: Mapping[str, str] | None = None, timeout: float = READ_TIMEOUT) -> dict[str, Any]:
    """GET a JSON object."""

    def load(response: httpx.Response) -> dict[str, Any]:
        response.read()
        return parse_json(response)

    return read(url, load, headers=headers, timeout=timeout)


def poll[T](check: Callable[[], T | None], *, timeout: float, interval: float = 2.0) -> T | None:
    """Call ``check`` until it returns a value; None means the time ran out.

    ``check`` returns None while the job runs and raises `BackendError` when it fails.
    It is always called at least once, so ``timeout=0`` is a single look.
    """
    deadline = time.monotonic() + timeout
    while (value := check()) is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        sleep(min(interval, remaining))
    return value
