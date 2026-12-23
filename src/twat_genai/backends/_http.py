# this_file: src/twat_genai/backends/_http.py
"""HTTP for backends: submit once, retry only reads.

Error messages carry the host and path only, because query strings can hold secrets.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import Any, Literal

import httpx
from loguru import logger

from twat_genai.backends._secrets import SECRETS, is_url, redact
from twat_genai.backends.base import BackendError

READ_ATTEMPTS = 3
JOB_ATTEMPTS = 5
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
WRITE_TIMEOUT = 300.0
READ_TIMEOUT = 60.0
ERROR_CHARS = 500
MAYBE_ACCEPTED = "The job may have been accepted: check your account before submitting it again"


class ReadError(BackendError):
    """A temporary failure of a read-only operation."""


class HTTPStatusError(BackendError):
    """An HTTP refusal with a status code the caller can inspect."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def new_client(timeout: float) -> httpx.Client:
    """Create a client. Tests replace this function to stay offline."""
    return httpx.Client(timeout=timeout, follow_redirects=True)


def sleep(seconds: float) -> None:
    """Pause between reads. Tests replace this function to stay fast."""
    time.sleep(seconds)


def _place(url: str) -> str:
    parsed = httpx.URL(url)
    return redact(f"{parsed.host}{parsed.path}")


def _check(response: httpx.Response, url: str, *, retryable: bool = False, include_body: bool = True) -> None:
    if response.is_success:
        return
    msg = f"{_place(url)} answered HTTP {response.status_code}"
    if include_body:
        with suppress(httpx.HTTPError):
            response.read()
            detail = redact(response.text.strip())[:ERROR_CHARS]
            msg += f": {detail or response.reason_phrase}"
    if retryable:
        raise ReadError(msg)
    if response.is_client_error:
        raise HTTPStatusError(msg, response.status_code)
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
    return submit("POST", url, headers=headers, timeout=timeout, **kwargs)


def submit(
    method: str, url: str, *, headers: Mapping[str, str], timeout: float = WRITE_TIMEOUT, **kwargs: Any
) -> httpx.Response:
    """Send one reference upload (PUT) or one paid request (POST or GET)."""
    outcome = "Reference upload failed. No job was submitted" if method == "PUT" else MAYBE_ACCEPTED
    try:
        logger.debug(f"{method} {_place(url)}")
        with new_client(timeout) as client:
            # A redirect would be a second submission.
            response = client.request(method, url, headers=dict(headers), follow_redirects=False, **kwargs)
    except (httpx.InvalidURL, httpx.UnsupportedProtocol) as err:
        msg = f"Invalid endpoint URL ({err}); nothing was submitted"
        raise BackendError(msg) from err
    except (httpx.ConnectError, httpx.ConnectTimeout) as err:
        msg = f"Cannot connect to {_place(url)}; nothing was submitted"
        raise BackendError(msg) from err
    except httpx.HTTPError as err:
        msg = f"No answer from {_place(url)} ({type(err).__name__}). {outcome}"
        raise BackendError(msg) from err
    try:
        _check(response, url)
    except BackendError as err:
        if response.is_server_error:
            msg = f"{err}\n{outcome}"
            raise BackendError(msg) from err
        raise
    return response


def submission_error(response: httpx.Response, error: BackendError) -> BackendError:
    """Keep evidence when a successful submission returned an unreadable answer."""
    detail = redact(response.text)
    if not is_url(detail.strip()):
        detail = detail[:ERROR_CHARS]
    evidence = "" if not detail or repr(detail) in str(error) else f": {detail}"
    return BackendError(f"{error}{evidence}\n{MAYBE_ACCEPTED}")


def submit_json(url: str, *, headers: Mapping[str, str], **kwargs: Any) -> dict[str, Any]:
    """Submit once and expect a JSON object."""
    response = post(url, headers=headers, **kwargs)
    try:
        return parse_json(response)
    except BackendError as err:
        raise submission_error(response, err) from err


@contextmanager
def _stream(
    client: httpx.Client,
    method: str,
    url: str,
    headers: Mapping[str, str] | None,
    json: Any,
) -> Iterator[httpx.Response]:
    """Close redirects without buffering their bodies. Never forward a body or caller credentials."""
    target = httpx.URL(url)
    for _ in range(client.max_redirects + 1):
        # httpx logs URLs, including redirect targets and provider-supplied media links.
        values = {target.username, target.password, *target.path.split("/")}
        values.update(value for _, value in target.params.multi_items())
        if SECRETS.intersection(values):
            msg = "Refusing a URL containing an API credential"
            raise BackendError(msg)
        with client.stream(method, target, headers=headers, json=json, follow_redirects=False) as response:
            if method.upper() != "GET" or json is not None or response.next_request is None:
                yield response
                return
            target = response.next_request.url
            headers = None
    msg = f"Too many redirects from {_place(url)}"
    raise BackendError(msg)


def retry_read[T](fetch: Callable[[], T], *, attempts: int = JOB_ATTEMPTS) -> T:
    """Give each read a fresh budget. Never wrap a submission or a whole job."""
    for attempt in range(1, attempts + 1):
        try:
            return fetch()
        except ReadError as err:
            if attempt == attempts:
                raise
            logger.debug(f"Retrying read after attempt {attempt} ({type(err).__name__})")
            sleep(min(2.0**attempt, 10.0))
    raise AssertionError


def read[T](
    url: str,
    use: Callable[[httpx.Response], T],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = READ_TIMEOUT,
    method: str = "GET",
    json: Any = None,
    include_error_body: bool = True,
    job: Literal["status", "result"] | None = None,
) -> T:
    """Read ``url`` and return ``use(response)``, retrying temporary failures.

    Non-GET methods are only for calls that change nothing and cost nothing, because
    they may be repeated. Only GETs without a body follow redirects.
    The response is streamed, so ``use`` can write a large body straight to disk.
    A failure inside ``use`` while reading the body restarts the request.
    """

    def fetch() -> T:
        try:
            with new_client(timeout) as client, _stream(client, method, url, headers, json) as response:
                status = response.status_code
                retryable = status in RETRY_STATUSES or (
                    job is not None and (status == 404 or response.is_server_error)
                )
                if job == "result" and response.is_client_error:
                    retryable = True  # A CDN can refuse a result until it has propagated.
                _check(response, url, retryable=retryable, include_body=include_error_body)
                return use(response)
        except httpx.HTTPError as err:
            msg = f"Cannot read {_place(url)} ({type(err).__name__})"
            raise ReadError(msg) from err
        except httpx.InvalidURL as err:
            msg = "The provider or caller supplied an invalid URL"
            raise BackendError(msg) from err

    return retry_read(fetch, attempts=JOB_ATTEMPTS if job else READ_ATTEMPTS)


def get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = READ_TIMEOUT,
    method: str = "GET",
    json: Any = None,
    job: bool = False,
) -> dict[str, Any]:
    """Read a JSON object. Non-GETs may repeat and must be free of charges and side effects."""

    def load(response: httpx.Response) -> dict[str, Any]:
        response.read()
        try:
            return parse_json(response)
        except BackendError as err:
            if job:
                raise ReadError(str(err)) from err
            raise

    return read(url, load, headers=headers, timeout=timeout, method=method, json=json, job="status" if job else None)


def model_list(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = READ_TIMEOUT,
    method: str = "GET",
    json: Any = None,
) -> list[Any]:
    """Read a provider catalogue, either an array or a data envelope."""

    def load(response: httpx.Response) -> list[Any]:
        response.read()
        try:
            value = response.json()
        except ValueError:
            value = None
        if isinstance(value, dict):
            message = value.get("message") or value.get("error")
            if message and (value.get("status") == "error" or not isinstance(value.get("data"), list)):
                raise BackendError(str(message))
            value = value.get("data")
        if not isinstance(value, list):
            msg = f"{response.request.url.host} did not return a model list"
            raise BackendError(msg)
        return value

    return read(url, load, headers=headers, timeout=timeout, method=method, json=json)


def poll[T](check: Callable[[], T | None], *, timeout: float, interval: float | Callable[[], float] = 2.0) -> T | None:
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
        sleep(min(interval() if callable(interval) else interval, remaining))
