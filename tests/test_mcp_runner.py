# this_file: tests/test_mcp_runner.py
"""Offline account transport with one local Python child for stdin delivery."""

import json
import subprocess
import sys
import time
from unittest.mock import MagicMock, Mock, patch

import pytest

from twat_genai import BackendError, generate, query
from twat_genai.backends import _http, _io, _mcp


@pytest.fixture
def child(monkeypatch: pytest.MonkeyPatch) -> Mock:
    process = Mock(return_value=subprocess.CompletedProcess([], 0, b'{"job_id":"abc"}', b""))
    monkeypatch.setattr(_mcp, "_execute", process)
    monkeypatch.setattr(_http, "time", Mock(monotonic=Mock(return_value=0)))
    monkeypatch.setattr("shutil.which", lambda exe: exe)
    return process


def test_submit_when_buffered_then_override_environment(child: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONUNBUFFERED", "0")
    generate("t2i", "cloud", backend="higgsfield", wait=False)
    assert child.call_args.kwargs["env"]["PYTHONUNBUFFERED"] == "1"


@pytest.mark.parametrize(("key", "header"), [("TOBYFLOW_MCP_AUTH", "Bearer"), ("FAL_KEY", "API-key")])
def test_credentials_when_scheme_then_redact_both_forms(
    key: str, header: str, child: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential = header + " private-key"
    monkeypatch.setenv(key, credential)
    if key != "TOBYFLOW_MCP_AUTH":
        _io.api_key(key)
    child.return_value = subprocess.CompletedProcess([], 1, "", f"{credential} and private-key")
    with pytest.raises(BackendError, match=r"\*\*\* and \*\*\*"):
        _mcp.run(["mcx-tobyflow" if key == "TOBYFLOW_MCP_AUTH" else "mcx-pika"], kind="listing")


def test_heygen_when_surrounding_text_then_extract_object(child: Mock) -> None:
    child.return_value = subprocess.CompletedProcess([], 0, '[info] ready\n{"job_id":"abc"} done', "")
    assert _mcp.run(["mcx-heygen"], kind="result") == {"job_id": "abc"}


def test_submit_when_missing_id_then_keep_text_alongside_structured_data(child: Mock) -> None:
    envelope = {"structuredContent": {"cost": 123}, "content": [{"type": "text", "text": "Ticket xyz"}]}
    child.return_value = subprocess.CompletedProcess([], 0, json.dumps(envelope), "")
    with pytest.raises(BackendError, match="Ticket xyz") as error:
        generate("t2i", "cloud", backend="higgsfield", wait=False)
    assert "123" in str(error.value)


def test_submit_when_interrupted_then_warn_and_propagate(child: Mock, warnings: list[str]) -> None:
    child.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        generate("t2i", "cloud", backend="higgsfield")
    assert _http.MAYBE_ACCEPTED in "".join(warnings)
    child.assert_called_once()


@pytest.mark.parametrize(
    ("out", "err"),
    [
        ('{"isError":true,"content":[{"type":"text","text":"denied"}]}', ""),
        ("", "Not signed in"),
        ("Not signed in", ""),
        ('{"error":"Not signed in"}', ""),
        ('{"message":"Not signed in"}', ""),
        ('{"content":[{"type":"text","text":"Not signed in"}]}', ""),
        ('{"ok":false,"error":"denied"}', ""),
        ('{"error":"denied"}', ""),
    ],
)
def test_query_when_provider_refuses_then_raise_immediately(out: str, err: str, child: Mock) -> None:
    child.return_value = subprocess.CompletedProcess([], int(bool(err)), out, err)
    with pytest.raises(BackendError, match=r"denied|Not signed in") as error:
        query("higgsfield", "t2i:abc")
    assert "t2i:abc" in str(error.value) and "No media" not in str(error.value)
    child.assert_called_once()


def test_query_when_tobyflow_nonzero_then_keep_terminal_reason(child: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOBYFLOW_MCP_KEY", "private-key")
    body = {"status": "failed", "error_message": "out of credits"}
    envelope = {"isError": True, "content": [{"type": "text", "text": json.dumps(body)}]}
    child.return_value = subprocess.CompletedProcess([], 1, json.dumps(envelope), "")
    with pytest.raises(BackendError, match="out of credits"):
        query("tobyflow", "t2i:abc")
    child.assert_called_once()


def test_execute_when_child_reads_late_then_deliver_full_payload() -> None:
    script = "import sys, time; time.sleep(2.2); print(len(sys.stdin.buffer.read()))"
    args = [sys.executable, "-I", "-S", "-c", script]
    payload = b"x" * (1 << 20)
    with patch("tests.conftest._active", None), patch("subprocess.Popen", wraps=subprocess.Popen) as launch:
        result = _mcp._execute(args, env={}, timeout=3.5, input=payload)
    launch.assert_called_once()
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == len(payload)


@pytest.mark.parametrize("final_output", [True, False])
def test_submit_when_complete_stdout_then_stop_hung_process(
    monkeypatch: pytest.MonkeyPatch, final_output: bool
) -> None:
    now = 0.0
    reply = b'{"job_id":"accepted"}'

    def stalled(*, timeout: float) -> None:
        nonlocal now
        if not now:
            assert launch.call_args.kwargs["stdin"].read() == b'{"test": true}'
        now += timeout
        if now > 4 and not final_output:
            raise subprocess.TimeoutExpired([], timeout)
        raise subprocess.TimeoutExpired([], timeout, output=reply if now >= 4 else reply[:5])

    process = MagicMock()
    process.__enter__.return_value = process
    process.communicate.side_effect = stalled
    launch = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr("shutil.which", lambda exe: exe)
    result = _mcp.run(["mcx-higgsfield"], kind="result", paid=True, stdin={"test": True}, timeout=300)
    assert result == {"job_id": "accepted"} and 4 <= now < 10
    launch.assert_called_once()
    process.kill.assert_called_once()


def test_status_when_prompt_mentions_auth_then_use_actual_status(child: Mock) -> None:
    data = {"status": "completed", "url": "https://example.test/done", "prompt": "portrait of a not signed in user"}
    envelope = {"content": [{"type": "text", "text": json.dumps(data)}]}
    child.return_value = subprocess.CompletedProcess([], 0, json.dumps(envelope), "")
    assert _mcp.run(["mcx-higgsfield"], kind="result") == data


def test_query_when_exit_nonzero_and_failed_then_report_reason(child: Mock) -> None:
    child.return_value = subprocess.CompletedProcess([], 1, '{"status":"failed","reason":"policy"}', "")
    with pytest.raises(BackendError, match="policy"):
        query("higgsfield", "t2i:sample")
    child.assert_called_once()


def test_pika_failed_request_id_is_not_a_quote(child: Mock) -> None:
    child.side_effect = [
        subprocess.CompletedProcess([], 0, '[{"name":"create-image","parameters":[{"name":"prompt"}]}]', ""),
        subprocess.CompletedProcess([], 0, '{"request_id":"quote","status":"failed","reason":"policy"}', ""),
    ]
    with pytest.raises(BackendError, match="policy"):
        generate("t2i", "test", backend="pika")


def test_service_mixed_error_is_not_a_success(child: Mock) -> None:
    from twat_genai.service import service

    child.side_effect = [
        subprocess.CompletedProcess([], 0, '[{"name":"check","parameters":[]}]', ""),
        subprocess.CompletedProcess([], 0, '{"error":"policy","results":[{"status":"failed"}]}', ""),
    ]
    with pytest.raises(BackendError, match="policy"):
        service("magnific", "run", "check")


def test_pixverse_when_interrupted_then_report_reusable_key(child: Mock, warnings: list[str]) -> None:
    child.side_effect = [
        subprocess.CompletedProcess([], 0, '{"capability":{"parameters":{"prompt":{"flag":"--prompt"}}}}', ""),
        subprocess.CompletedProcess([], 0, '{"credits":{"total":3}}', ""),
        KeyboardInterrupt,
    ]
    with pytest.raises(KeyboardInterrupt):
        generate("t2i", "test", backend="pixverse", idempotency_key="same-key")
    assert "same-key" in "".join(warnings)
