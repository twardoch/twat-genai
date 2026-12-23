# this_file: tests/test_http.py
"""Writes are sent once. Job reads get five attempts and other reads get three."""

from __future__ import annotations

import json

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


@pytest.mark.parametrize("target", ["https://cdn.test/x", "http://api.test/x", "https://api.test:8443/x"])
def test_read_when_redirected_to_another_host_then_key_headers_are_dropped(wire, target):
    headers = {"x-goog-api-key": "KEY1", "Authorization": "Bearer KEY2"}
    replies = iter([httpx.Response(302, headers={"location": target}), httpx.Response(200, json={"ok": 1})])
    wire.handler = lambda request: next(replies)
    assert _http.get_json(URL, headers=headers) == {"ok": 1}
    assert wire.requests[0].headers["x-goog-api-key"] == "KEY1"
    assert all("KEY" not in value for value in wire.requests[1].headers.values())


def test_read_when_redirected_within_origin_then_key_headers_are_dropped(wire):
    replies = iter([httpx.Response(302, headers={"location": "/x"}), httpx.Response(200, json={})])
    wire.handler = lambda request: next(replies)
    _http.get_json(URL, headers={"x-api-key": "KEY"})
    assert "x-api-key" not in wire.requests[1].headers


def test_read_when_redirect_loop_then_stop_at_client_limit(wire):
    wire.handler = lambda request: httpx.Response(302, headers={"location": "/x"})
    with pytest.raises(BackendError, match="redirect"):
        _http.get_json(URL, headers={"x-api-key": "KEY"})
    with _http.new_client(timeout=1) as client:
        assert len(wire.requests) == 1 + client.max_redirects


def test_get_json_when_method_is_post_then_retried_as_a_read(wire):
    replies = iter([httpx.Response(503), httpx.Response(200, json={"ok": 1})])
    wire.handler = lambda request: next(replies)
    payload = {"key": "KEY", "job": "1"}
    assert _http.get_json(URL, method="POST", json=payload) == {"ok": 1}
    assert [json.loads(request.content) for request in wire.sent("POST")] == [payload, payload]


@pytest.mark.parametrize(("status", "attempts"), [(503, 3), (307, 1)])
def test_get_json_when_post_read_fails_then_no_submission_warning_or_redirect(wire, status, attempts):
    wire.handler = lambda request: httpx.Response(status, headers={"location": "https://cdn.test/"})
    with pytest.raises(BackendError, match=f"HTTP {status}") as caught:
        _http.get_json(URL, method="POST", json={"key": "SECRET"})
    assert "accepted" not in str(caught.value)
    assert len(wire.requests) == attempts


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


@pytest.mark.parametrize("handler", [fail_with(httpx.ReadError("offline")), lambda request: httpx.Response(503)])
def test_poll_when_reads_fail_then_none(wire, handler):
    wire.handler = handler
    assert _http.poll(lambda: _http.get_json(URL), timeout=60) is None
    assert len(wire.requests) == 3


@pytest.mark.parametrize("status", [401, 404])
def test_poll_when_permanently_refused_then_backend_error(wire, status):
    wire.handler = lambda request: httpx.Response(status)
    with pytest.raises(BackendError, match=f"HTTP {status}"):
        _http.poll(lambda: _http.get_json(URL), timeout=60)
    assert len(wire.requests) == 1


@pytest.mark.parametrize("body", [[{"name": "a"}], {"data": [{"name": "a"}]}])
def test_model_list_when_array_or_envelope_then_entries(wire, body):
    wire.handler = lambda request: httpx.Response(200, json=body)
    assert _http.model_list(URL) == [{"name": "a"}]


@pytest.mark.parametrize("body", [b"oops", b"{}", b'{"data":"wrong"}'])
def test_model_list_when_invalid_then_backend_error(wire, body):
    wire.handler = lambda request: httpx.Response(200, content=body)
    with pytest.raises(BackendError, match="model list"):
        _http.model_list(URL)


def test_poll_when_provider_updates_eta_then_uses_latest_interval(monkeypatch):
    sleeps = []
    monkeypatch.setattr(_http, "sleep", sleeps.append)
    delays = iter([3, 10])
    states = iter([None, None, "done"])
    assert _http.poll(lambda: next(states), timeout=30, interval=lambda: next(delays)) == "done"
    assert sleeps == [3, 10]


def test_submit_when_model_refused_then_status_is_available(wire):
    wire.handler = lambda request: httpx.Response(404, text="Unknown model")
    with pytest.raises(_http.HTTPStatusError) as caught:
        _http.submit_json(URL, headers={}, json={})
    assert caught.value.status_code == 404
    assert "Unknown model" in str(caught.value)


def test_read_when_redirect_location_echoes_key_then_no_second_request(wire, monkeypatch):
    from twat_genai.backends import _io

    monkeypatch.setenv("QUOTIO_API_KEY", "private-quotio-token")
    key = _io.api_key("QUOTIO_API_KEY")
    wire.handler = lambda request: httpx.Response(302, headers={"location": f"https://cdn.test/?token={key}"})
    with pytest.raises(BackendError, match="credential") as error:
        _http.get_json(URL, headers={"Authorization": f"Bearer {key}"})
    assert key not in str(error.value)
    assert len(wire.requests) == 1


def test_read_when_short_key_occurs_in_hostname_then_public_url_still_works(wire, monkeypatch):
    from twat_genai.backends import _io

    monkeypatch.setenv("QUOTIO_API_KEY", "test")
    _io.api_key("QUOTIO_API_KEY")
    wire.handler = lambda request: httpx.Response(200, json={"status": "done"})
    assert _http.get_json("https://cdn.test/latest/movie") == {"status": "done"}


def test_download_when_result_stalls_then_read_timeout_on_each_attempt(wire, monkeypatch, tmp_path):
    from twat_genai.backends import _io
    from twat_genai.backends.base import MediaRequest

    class Stalled(httpx.SyncByteStream):
        def __iter__(self):
            yield b"partial"
            raise httpx.ReadTimeout("stalled")

    monkeypatch.setattr(
        _http, "new_client", lambda timeout: httpx.Client(timeout=timeout, transport=httpx.MockTransport(wire))
    )
    wire.handler = lambda request: httpx.Response(200, stream=Stalled())
    with pytest.raises(BackendError, match="ReadTimeout"):
        _io.save_media([URL], MediaRequest("t2v", "cat"))
    assert [req.extensions["timeout"]["read"] for req in wire.requests] == [_http.READ_TIMEOUT] * 5
    assert list(tmp_path.iterdir()) == [], "a stalled result must leave no partial file"


def test_submit_json_when_answer_is_a_long_result_url_then_preserve_it(wire):
    url = "https://cdn.test/paid.png?sig=" + "a" * 2500
    wire.handler = lambda req: httpx.Response(200, text=url)
    with pytest.raises(BackendError) as caught:
        _http.submit_json(URL, headers={})
    assert url in str(caught.value)
    assert len(wire.requests) == 1
