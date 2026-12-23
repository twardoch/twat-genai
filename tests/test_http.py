# this_file: tests/test_http.py
"""Writes are sent once; reads at most three times."""

from __future__ import annotations

import httpx
import pytest

from twat_genai.backends import _http
from twat_genai.backends.base import BackendError

URL = "https://api.test/v1/run?key=SECRET"


def fail_with(error):
    def handler(request):
        raise error

    return handler


@pytest.mark.parametrize("status", [429, 500, 503, 302])
def test_post_when_refused_then_sent_once(wire, status):
    wire.handler = lambda request: httpx.Response(status, text="too busy", headers={"location": "https://x.test"})
    with pytest.raises(BackendError, match=f"api.test/v1/run answered HTTP {status}: too busy") as caught:
        _http.post(URL, headers={}, json={})
    assert len(wire.requests) == 1
    assert "SECRET" not in str(caught.value)


def test_post_when_server_error_then_outcome_is_unknown(wire):
    wire.handler = lambda request: httpx.Response(504, text="gateway")
    with pytest.raises(BackendError, match=r"(?s)HTTP 504: gateway.*may have been accepted"):
        _http.post(URL, headers={}, json={})
    wire.handler = lambda request: httpx.Response(402, text="no balance")
    with pytest.raises(BackendError) as caught:
        _http.post(URL, headers={}, json={})
    assert "accepted" not in str(caught.value), "a client error is a clear refusal"


def test_post_when_no_answer_then_outcome_is_unknown_and_sent_once(wire):
    wire.handler = fail_with(httpx.ReadTimeout("slow"))
    with pytest.raises(BackendError, match="may have been accepted") as caught:
        _http.post(URL, headers={}, json={})
    assert len(wire.requests) == 1
    assert "SECRET" not in str(caught.value)


@pytest.mark.parametrize("error", [httpx.ConnectError("down"), httpx.UnsupportedProtocol("no scheme")])
def test_post_when_never_connected_then_says_nothing_was_submitted(wire, error):
    wire.handler = fail_with(error)
    with pytest.raises(BackendError, match="nothing was submitted"):
        _http.post(URL, headers={}, json={})


def test_get_json_when_temporary_failure_then_retried(wire):
    answers = iter([httpx.Response(503), httpx.Response(429), httpx.Response(200, json={"ok": 1})])
    wire.handler = lambda request: next(answers)
    assert _http.get_json(URL) == {"ok": 1}


@pytest.mark.parametrize(
    ("handler", "attempts"),
    [
        (lambda request: httpx.Response(503), 3),
        (fail_with(httpx.ReadError("cut")), 3),
        (lambda request: httpx.Response(404), 1),
        (lambda request: httpx.Response(200, json=[1]), 1),
        (lambda request: httpx.Response(200, text="<html>"), 1),
    ],
)
def test_get_json_when_failing_then_attempts_are_limited(wire, handler, attempts):
    wire.handler = handler
    with pytest.raises(BackendError) as caught:
        _http.get_json(URL)
    assert len(wire.requests) == attempts
    assert "SECRET" not in str(caught.value)


def test_socket_when_client_bypasses_the_fixture_then_blocked():
    with pytest.raises(AssertionError, match="tried to connect"), httpx.Client(trust_env=False) as client:
        client.get("http://127.0.0.1:9/")


def test_poll_when_done_or_out_of_time():
    states = iter([None, None, "done"])
    assert _http.poll(lambda: next(states), timeout=60) == "done"
    looks = []
    assert _http.poll(lambda: looks.append(1), timeout=0) is None
    assert len(looks) == 1, "timeout=0 still looks once"
