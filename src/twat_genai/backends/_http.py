# this_file: src/twat_genai/backends/_http.py
"""HTTP for backends: submit once, retry only reads.

Error messages carry the host and path only, because query strings can hold secrets.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar, copy_context
from threading import TIMEOUT_MAX, Thread
from typing import Any, Literal

import httpx
from loguru import logger

from twat_genai.backends._secrets import SECRETS, is_url, redact, redact_reply
from twat_genai.backends.base import BackendError

READ_ATTEMPTS = 3
JOB_ATTEMPTS = 5
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
WRITE_TIMEOUT = 300.0
READ_TIMEOUT = 60.0
ERROR_CHARS = 500
ERROR_BYTES = 4096
_DEADLINE: ContextVar[float | None] = ContextVar("poll_deadline", default=None)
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


def remaining(limit: float = TIMEOUT_MAX) -> float:
    """Cap a nested HTTP or account read at the current poll deadline."""
    deadline = _DEADLINE.get()
    if deadline is None:
        return limit
    left = deadline - time.monotonic()
    if left <= 0:
        msg = "Polling deadline reached"
        raise ReadError(msg)
    return min(limit, left)


class _TimedStream(httpx.SyncByteStream):
    """Stop trickling bodies before HTTPX buffers or decodes another chunk."""

    def __init__(self, stream: httpx.SyncByteStream) -> None:
        self.stream = stream

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self.stream:
            remaining()
            yield chunk

    def close(self) -> None:
        self.stream.close()


def _timed_read[T](fetch: Callable[[], T], deadline: float | None) -> T:
    """HTTPX bounds inactivity, not time spent across DNS, headers and body."""
    if deadline is None:
        return fetch()
    result: Future[T] = Future()

    def run() -> None:
        try:
            result.set_result(fetch())
        except BaseException as exc:
            result.set_exception(exc)

    Thread(target=copy_context().run, args=(run,), daemon=True).start()
    return result.result(timeout=min(TIMEOUT_MAX, deadline - time.monotonic()))


def _place(url: str) -> str:
    parsed = httpx.URL(url)
    return redact(f"{parsed.host}{parsed.path}")


def _error_detail(response: httpx.Response, end: float) -> str:
    """Bound the wire bytes before decoding. A compressed prefix may yield no text."""
    if not response.is_stream_consumed and response.headers.get("content-encoding", "identity") != "identity":
        return ""
    body = bytearray()
    for chunk in response.iter_bytes():
        body.extend(chunk[: ERROR_BYTES - len(body)])
        if len(body) == ERROR_BYTES or time.monotonic() >= end:
            break
    return redact_reply(body.decode(errors="replace"))[:ERROR_CHARS].strip()


def _check(
    response: httpx.Response, url: str, end: float, *, retryable: bool = False, include_body: bool = True
) -> None:
    if response.is_success:
        return
    msg = f"{_place(url)} answered HTTP {response.status_code}"
    if include_body and time.monotonic() < end:
        # Poll reads already run under their deadline. Standalone errors need their own cutoff.
        cutoff = None if response.is_stream_consumed or _DEADLINE.get() is not None else end
        with suppress(httpx.HTTPError, TimeoutError):
            detail = _timed_read(lambda: _error_detail(response, end), cutoff)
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
        end = time.monotonic() + timeout
        # A redirect would be a second submission.
        with (
            new_client(timeout) as client,
            client.stream(method, url, headers=dict(headers), follow_redirects=False, **kwargs) as response,
        ):
            _check(response, url, end)
            response.read()
    except BackendError as err:
        if response.is_server_error:
            msg = f"{err}\n{outcome}"
            raise BackendError(msg) from err
        raise
    except (httpx.InvalidURL, httpx.UnsupportedProtocol) as err:
        msg = f"Invalid endpoint URL ({err}); nothing was submitted"
        raise BackendError(msg) from err
    except (httpx.ConnectError, httpx.ConnectTimeout) as err:
        msg = f"Cannot connect to {_place(url)}; nothing was submitted"
        raise BackendError(msg) from err
    except httpx.HTTPError as err:
        msg = f"No answer from {_place(url)} ({type(err).__name__}). {outcome}"
        raise BackendError(msg) from err
    return response


def submission_error(response: httpx.Response, error: BackendError) -> BackendError:
    """Keep evidence when a successful submission returned an unreadable answer."""
    detail = redact_reply(response.text)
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
    timeout: float,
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
        with client.stream(
            method, target, headers=headers, json=json, follow_redirects=False, timeout=remaining(timeout)
        ) as response:
            remaining()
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
            value = fetch()
        except ReadError as err:
            if attempt == attempts:
                raise
            logger.debug(f"Retrying read after attempt {attempt} ({type(err).__name__})")
            sleep(remaining(min(2.0**attempt, 10.0)))
            remaining()
        except BackendError:
            remaining()
            raise
        else:
            remaining()
            return value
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

    attempts = JOB_ATTEMPTS if job else READ_ATTEMPTS
    attempts_left = attempts

    def fetch(client: httpx.Client, active: ExitStack) -> T:
        end = time.monotonic() + timeout
        with _stream(client, method, url, headers, json, timeout) as response:
            if _DEADLINE.get() is not None and isinstance(response.stream, httpx.SyncByteStream):
                response.stream = _TimedStream(response.stream)
                active.callback(response.close)
            status = response.status_code
            retryable = status in RETRY_STATUSES or (job is not None and (status == 404 or response.is_server_error))
            if job == "result" and response.is_client_error:
                retryable = True  # A CDN can refuse a result until it has propagated.
            include_body = include_error_body and not (retryable and attempts_left)
            _check(response, url, end, retryable=retryable, include_body=include_body)
            return use(response)

    def attempt() -> T:
        nonlocal attempts_left
        attempts_left -= 1
        try:
            with new_client(remaining(timeout)) as client, ExitStack() as active:
                return _timed_read(lambda: fetch(client, active), _DEADLINE.get())
        except (httpx.HTTPError, TimeoutError) as err:
            msg = f"Cannot read {_place(url)} ({type(err).__name__})"
            raise ReadError(msg) from err
        except httpx.InvalidURL as err:
            msg = "The provider or caller supplied an invalid URL"
            raise BackendError(msg) from err

    return retry_read(attempt, attempts=attempts)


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


def poll[T](
    check: Callable[[], T | None],
    *,
    timeout: float,
    interval: float | Callable[[], float] = 2.0,
    initial_delay: float = 0,
) -> T | None:
    """Call ``check`` until it returns a value. None means a timeout or temporary outage.

    ``check`` returns None while the job runs and raises `BackendError` when it fails.
    Zero requests a single look, with the usual per-read limits.
    """
    deadline = time.monotonic() + timeout if timeout else _DEADLINE.get()
    token = _DEADLINE.set(deadline)
    try:
        delay = initial_delay
        while True:
            if delay:
                sleep(remaining(delay))
                remaining()
            value = check()
            remaining()
            if value is not None or not timeout:
                return value
            delay = interval() if callable(interval) else interval
    except ReadError as err:
        logger.warning(f"Stopped polling, job state unknown: {err}")
        return None
    finally:
        _DEADLINE.reset(token)
