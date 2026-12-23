# this_file: tests/test_deadlines.py
"""One polling budget covers all reads until the job can be collected."""

import subprocess
from collections.abc import Iterator
from threading import Event
from unittest.mock import Mock

import httpx
import pytest

from tests.conftest import Wire
from twat_genai import BackendError, generate
from twat_genai.backends import _http, _mcp

URL = "https://api.test/status"


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    elapsed: list[float] = []
    monkeypatch.setattr(_http, "sleep", elapsed.append)
    monkeypatch.setattr(_http.time, "monotonic", lambda: sum(elapsed))
    return elapsed


def test_grok_when_zero_timeout_then_wait_before_single_read(
    wire: Wire, clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "job"})
        assert clock == [2.5]
        return httpx.Response(200, json={"status": "processing"})

    wire.handler = handler
    assert generate("t2v", "cat", backend="quotio-grok", timeout=0).job_id == "t2v:job"
    assert len(wire.sent("GET")) == 1


@pytest.mark.parametrize("timeout", [1, 3])
def test_grok_when_status_missing_then_initial_wait_and_retries_share_timeout(
    timeout: int, wire: Wire, clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda req: (
        httpx.Response(200, json={"request_id": "job"}) if req.method == "POST" else httpx.Response(404)
    )
    result = generate("t2v", "cat", backend="quotio-grok", timeout=timeout)
    assert result.job_id == "t2v:job" and not result.files
    assert sum(clock) <= timeout and len(wire.sent("POST")) == 1
    assert len(wire.sent("GET")) == (0 if timeout == 1 else 1)
    if timeout == 3:
        assert set(wire.sent("GET")[0].extensions["timeout"].values()) == {0.5}


def test_fal_when_result_stalls_then_no_late_sibling_or_retry(
    wire: Wire, clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAL_KEY", "fal-test-key")

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": str(len(wire.requests))})
        if req.url.path.endswith("/status"):
            clock.append(1)
            return httpx.Response(200, json={"status": "COMPLETED"})
        clock.append(2)
        raise httpx.ReadTimeout("slow")

    wire.handler = handler
    result = generate("t2i", "{cat,dog}", backend="fal", expand=True, timeout=3)
    assert result.job_id == "t2i:fal-ai/flux-lora/1,t2i:fal-ai/flux-lora/2"
    assert sum(clock) == 3
    assert [r.extensions["timeout"]["connect"] for r in wire.sent("GET")] == [3, 2]


def test_account_when_unreadable_then_bound_child_and_retries(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    submit = subprocess.CompletedProcess([], 0, '{"job_id":"abc"}', "")
    child = Mock(side_effect=[submit] + [subprocess.CompletedProcess([], 0, "{}", "")] * 5)
    monkeypatch.setattr(_mcp, "_execute", child)
    monkeypatch.setattr("shutil.which", lambda name: name)
    result = generate("t2i", "cat", backend="higgsfield", timeout=3)
    assert result.job_id == "t2i:abc" and not result.files
    assert [call.kwargs["timeout"] for call in child.call_args_list[1:]] == [3, 1]
    assert sum(clock) <= 3


@pytest.mark.parametrize("status", [200, 401, 503])
def test_poll_when_body_trickles_then_stop_at_deadline(status: int, wire: Wire, clock: list[float]) -> None:
    class Slow(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            for byte in b'{"ok": true}':
                clock.append(1)
                yield bytes([byte])

    wire.handler = lambda req: httpx.Response(status, stream=Slow())
    assert _http.poll(lambda: _http.get_json(URL, job=True), timeout=3) is None
    assert sum(clock) <= 3
    assert len(wire.requests) == (2 if status == 503 else 1)


def test_poll_when_body_blocks_after_headers_then_caller_returns_before_release(wire: Wire) -> None:
    release = Event()

    class Blocked(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b"{"
            assert release.wait(1), "poll waited for a stalled body"
            yield b"}"

    replies: list[httpx.Response] = []

    def handler(req: httpx.Request) -> httpx.Response:
        # A coarse clock can leave time for one more try, which needs its own unread body.
        replies.append(httpx.Response(200, stream=Blocked()))
        return replies[-1]

    wire.handler = handler
    try:
        assert _http.poll(lambda: _http.get_json(URL), timeout=0.1) is None
        assert replies and all(reply.is_closed for reply in replies)
    finally:
        release.set()


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_error_when_large_then_read_only_bounded_final_diagnostic(method: str, wire: Wire) -> None:
    reads: list[int] = []

    class Error(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            for _ in range(10):
                reads.append(len(wire.requests))
                yield b"busy" * 256

    wire.handler = lambda req: httpx.Response(503, stream=Error())
    with pytest.raises(BackendError, match="503: busy"):
        if method == "POST":
            _http.post(URL, headers={})
        else:
            _http.get_json(URL)
    assert set(reads) == {3 if method == "GET" else 1}
    assert len(reads) <= 4


@pytest.mark.parametrize("late_answer", [True, False])
def test_account_when_child_times_out_then_job_is_pending(
    late_answer: bool, clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    def execute(args: list[str], *, timeout: float, **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "higgsfield--job-status" in args:
            clock.append(timeout)
            if late_answer:
                return subprocess.CompletedProcess(args, 0, '{"status":"failed","message":"too late"}', "")
            raise subprocess.TimeoutExpired(args, timeout)
        return subprocess.CompletedProcess(args, 0, '{"job_id":"abc"}', "")

    monkeypatch.setattr(_mcp, "_execute", execute)
    monkeypatch.setattr("shutil.which", lambda name: name)
    result = generate("t2i", "cat", backend="higgsfield", timeout=3)
    assert result.job_id == "t2i:abc" and not result.files and clock == [3]


def test_poll_when_read_finishes_at_deadline_then_ignore_late_result(wire: Wire, clock: list[float]) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        clock.append(3)
        return httpx.Response(200, json={"status": "done"})

    wire.handler = handler
    assert _http.poll(lambda: _http.get_json(URL), timeout=3) is None
    assert _http.get_json(URL) == {"status": "done"}


def test_error_when_compressed_then_bound_bytes_before_decoding(wire: Wire) -> None:
    class LargeHeader(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield bytes.fromhex("1f8b08040000000000ffffff")  # gzip with a 65535-byte extra field
            yield bytes(4096)
            raise AssertionError("read beyond the diagnostic limit")

    wire.handler = lambda req: httpx.Response(400, headers={"content-encoding": "gzip"}, stream=LargeHeader())
    with pytest.raises(BackendError, match="HTTP 400"):
        _http.get_json(URL)


def test_account_when_deadline_expires_before_lookup_then_keep_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_http, "time", Mock(monotonic=Mock(return_value=100)))
    child = Mock(return_value=subprocess.CompletedProcess([], 0, '{"job_id":"abc"}', ""))
    monkeypatch.setattr(_mcp, "_execute", child)
    monkeypatch.setattr("shutil.which", lambda name: name)
    result = generate("t2i", "cat", backend="higgsfield", timeout=1e-16)
    assert result.job_id == "t2i:abc" and not result.files
    child.assert_called_once()


def test_error_when_secret_crosses_byte_limit_then_no_partial_token(wire: Wire) -> None:
    _http.SECRETS.add("example_secret_key")
    wire.handler = lambda req: httpx.Response(400, content=b" " * 4082 + b"example_secret_key")
    with pytest.raises(BackendError, match="HTTP 400") as caught:
        _http.get_json(URL)
    assert "example_secret" not in str(caught.value)


def test_account_when_launch_takes_time_then_only_wait_for_remainder(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    process = MagicMock()
    process.__enter__.return_value = process
    process.returncode = 0
    process.communicate.return_value = (b'{"status":"running"}', b"")

    def launch(*args: object, **kwargs: object) -> MagicMock:
        clock.append(1)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr("shutil.which", lambda name: name)
    assert _http.poll(lambda: _mcp.run(["mock"], kind="result"), timeout=1.5) == {"status": "running"}
    assert process.communicate.call_args.kwargs["timeout"] == 0.5


def test_poll_when_read_callback_consumes_stream_then_stop_at_deadline(wire: Wire, clock: list[float]) -> None:
    class Slow(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            for _ in range(10):
                clock.append(1)
                yield b"x"

    wire.handler = lambda req: httpx.Response(200, stream=Slow())
    assert _http.poll(lambda: _http.read(URL, httpx.Response.read), timeout=3) is None
    assert sum(clock) == 3


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_error_when_headers_exhaust_timeout_then_skip_diagnostic(method: str, wire: Wire, clock: list[float]) -> None:
    class Unused(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            raise AssertionError("no time left for a diagnostic")

    def handler(req: httpx.Request) -> httpx.Response:
        clock.append(3)
        return httpx.Response(400, stream=Unused())

    wire.handler = handler
    with pytest.raises(BackendError, match="HTTP 400"):
        if method == "POST":
            _http.post(URL, headers={}, timeout=3)
        else:
            _http.get_json(URL, timeout=3)


def test_error_when_diagnostic_stalls_then_keep_status_without_waiting(wire: Wire) -> None:
    release = Event()

    class Blocked(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            assert release.wait(1), "error body outlived its budget"
            yield b"slow"

    wire.handler = lambda req: httpx.Response(400, stream=Blocked())
    try:
        with pytest.raises(_http.HTTPStatusError, match="HTTP 400"):
            _http.get_json(URL, timeout=0.1)
    finally:
        release.set()
