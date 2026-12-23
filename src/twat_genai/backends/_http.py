# this_file: src/twat_genai/backends/_http.py
"""HTTP for backends: writes are sent once, reads are tried at most three times.

Error messages carry the host and path only, because query strings can hold secrets.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import Any

import httpx
from loguru import logger

from twat_genai.backends._secrets import redact
from twat_genai.backends.base import BackendError

READ_ATTEMPTS = 3
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
WRITE_TIMEOUT = 300.0
READ_TIMEOUT = 60.0
ERROR_CHARS = 500
MAYBE_ACCEPTED = "The job may have been accepted: check your account before submitting it again"


class ReadError(BackendError):
    """A temporary read failure that persisted through all attempts."""


def new_client(timeout: float) -> httpx.Client:
    """Create a client. Tests replace this function to stay offline."""
    return httpx.Client(timeout=timeout, follow_redirects=True)


def sleep(seconds: float) -> None:
    """Pause between reads. Tests replace this function to stay fast."""
    time.sleep(seconds)


def _place(url: str) -> str:
    parsed = httpx.URL(url)
    return redact(f"{parsed.host}{parsed.path}")


def _check(response: httpx.Response, url: str, *, reading: bool = False, include_body: bool = True) -> None:
    if response.is_success:
        return
    error = ReadError if reading and response.status_code in RETRY_STATUSES else BackendError
    msg = f"{_place(url)} answered HTTP {response.status_code}"
    if not include_body:
        raise error(msg)
    with suppress(httpx.HTTPError):
        response.read()
        detail = redact(response.text.strip())[:ERROR_CHARS]
        msg += f": {detail or response.reason_phrase}"
    raise error(msg)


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


def submission_error(response: httpx.Response, error: BackendError) -> BackendError:
    """Keep evidence when a successful submission returned an unreadable answer."""
    detail = redact(response.text)[:ERROR_CHARS]
    evidence = "" if not detail or repr(detail) in str(error) else f": {detail}"
    return BackendError(f"{error}{evidence}\n{MAYBE_ACCEPTED}")


def submit_json(url: str, *, headers: Mapping[str, str], **kwargs: Any) -> dict[str, Any]:
    """Submit once and expect a JSON object."""
    response = post(url, headers=headers, **kwargs)
    try:
        return parse_json(response)
    except BackendError as err:
        raise submission_error(response, err) from err


def remaining(deadline: float) -> float:
    """Stop a download once the shared transfer budget runs out."""
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        msg = "Download exceeded its time limit"
        raise BackendError(msg)
    return seconds


@contextmanager
def _stream(
    client: httpx.Client,
    method: str,
    url: str,
    headers: Mapping[str, str] | None,
    json: Any,
    deadline: float | None,
) -> Iterator[httpx.Response]:
    """Close redirects without buffering their bodies. Never forward a body or foreign credentials."""
    origin = target = httpx.URL(url)
    for _ in range(client.max_redirects + 1):
        timeout = remaining(deadline) if deadline is not None else client.timeout
        with client.stream(
            method, target, headers=headers, json=json, timeout=timeout, follow_redirects=False
        ) as response:
            if method.upper() != "GET" or json is not None or response.next_request is None:
                yield response
                return
            target = response.next_request.url
            if (target.scheme, target.netloc) != (origin.scheme, origin.netloc):
                headers = None
    msg = f"Too many redirects from {_place(url)}"
    raise BackendError(msg)


def read[T](
    url: str,
    use: Callable[[httpx.Response], T],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = READ_TIMEOUT,
    method: str = "GET",
    json: Any = None,
    deadline: float | None = None,
) -> T:
    """Read ``url`` and return ``use(response)``, retrying temporary failures.

    Non-GET methods are only for calls that change nothing and cost nothing, because
    they may be repeated. Only GETs without a body follow redirects.
    The response is streamed, so ``use`` can write a large body straight to disk.
    A failure inside ``use`` while reading the body restarts the request.
    """

    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            with new_client(timeout) as client, _stream(client, method, url, headers, json, deadline) as response:
                if response.status_code not in RETRY_STATUSES or attempt == READ_ATTEMPTS:
                    _check(response, url, reading=True, include_body=deadline is None)
                    return use(response)
                problem = f"HTTP {response.status_code}"
        except httpx.HTTPError as err:
            problem = type(err).__name__
            if attempt == READ_ATTEMPTS:
                msg = f"Cannot read {_place(url)} after {READ_ATTEMPTS} attempts ({problem})"
                raise ReadError(msg) from err
        except httpx.InvalidURL as err:
            msg = "The provider or caller supplied an invalid URL"
            raise BackendError(msg) from err
        logger.debug(f"{method} {_place(url)}: {problem}, attempt {attempt}")
        delay = 2.0**attempt
        sleep(delay if deadline is None else min(delay, remaining(deadline)))
    raise AssertionError  # the last attempt always returns or raises


def get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = READ_TIMEOUT,
    method: str = "GET",
    json: Any = None,
) -> dict[str, Any]:
    """Read a JSON object. Non-GETs may repeat and must be free of charges and side effects."""

    def load(response: httpx.Response) -> dict[str, Any]:
        response.read()
        return parse_json(response)

    return read(url, load, headers=headers, timeout=timeout, method=method, json=json)


def poll[T](check: Callable[[], T | None], *, timeout: float, interval: float = 2.0) -> T | None:
    """Call ``check`` until it returns a value. None means a timeout or temporary outage.

    ``check`` returns None while the job runs and raises `BackendError` when it fails.
    It is always called at least once, so ``timeout=0`` is a single look.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            if (value := check()) is not None:
                return value
        except ReadError as err:
            logger.warning(f"Stopped polling, job state unknown: {err}")
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        sleep(min(interval, remaining))
