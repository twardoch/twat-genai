# this_file: tests/test_mcp.py
"""Offline child transport and exact service dispatch."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from twat_genai import BackendError
from twat_genai.backends import _mcp, _secrets


@pytest.fixture
def child(monkeypatch):
    process = Mock()
    monkeypatch.setattr("twat_genai.backends._mcp._execute", process)
    monkeypatch.setattr(_mcp.shutil, "which", lambda exe: exe)
    return process


def answer(data):
    return subprocess.CompletedProcess([], 0, json.dumps(data), "")


def test_timeout_with_complete_envelope_retains_submission(child):
    child.side_effect = subprocess.TimeoutExpired([], 2, output=b'{"structuredContent":{"job_id":"abc"}}')
    assert _mcp.run(["mcx-pika2", "--json", "create-image"], kind="result", paid=True) == {"job_id": "abc"}
    child.assert_called_once()


@pytest.mark.parametrize("data", [{"isError": True, "content": [{"text": "private-key"}]}, "private-key"])
def test_error_redaction(child, data):
    _secrets.SECRETS.add("private-key")
    child.return_value = answer(data)
    with pytest.raises(BackendError, match="accepted") as error:
        _mcp.run(["tool"], kind="result", paid=True)
    assert "private-key" not in str(error.value)
    child.assert_called_once()


@pytest.mark.parametrize("action", ["tools", "schema", "run"])
def test_service_dispatch(child, action, monkeypatch, capsys):
    import sys

    from twat_genai.__main__ import main

    declaration = {"name": "heygen--list-voices", "parameters": [{"name": "voice-id", "required": True}]}
    child.side_effect = [answer([declaration]), answer({"content": [{"type": "text", "text": '{"id":"job"}'}]})]
    argv = ["twat-genai", "service", "heygen", action]
    if action != "tools":
        argv.append(declaration["name"])
    if action == "run":
        argv += ["--params", '{"voice_id":"007"}', "--save_response", "response.json"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert child.call_args_list[0].args[0] == ["mcx-heygen", "--list", "--json"]
    output = json.loads(capsys.readouterr().out)
    if action == "run":
        from pathlib import Path

        assert output == json.loads(Path("response.json").read_text()) == {"id": "job"}
        assert child.call_args.args[0] == ["mcx-heygen", "--json", "heygen--list-voices", "--voice-id", "007"]
        assert child.call_count == 2
    else:
        assert output == ([declaration] if action == "tools" else declaration)
        child.assert_called_once()


@pytest.mark.parametrize(
    ("tool", "params"),
    [("create", "{}"), ("pika--create", "{}"), ("pika--create", '{"size":"bogus"}'), ("pika--create", '{"x":"1"}')],
)
def test_service_run_requires_exact_tool_and_schema(child, tool, params):
    from twat_genai.service import service

    child.return_value = answer(
        [{"name": "pika--create", "parameters": [{"name": "size", "required": True, "choices": ["small"]}]}]
    )
    with pytest.raises(BackendError):
        service("pika", "run", tool, params)
    child.assert_called_once()


def test_service_dry_run_starts_nothing(child, capsys):
    from twat_genai.service import service

    service("pika", "run", "create", '{"my_flag":false}', dry_run=True)
    assert json.loads(capsys.readouterr().out) == ["mcx-pika", "--json", "create", "--my-flag", "false"]
    child.assert_not_called()


@pytest.fixture(
    params=[
        "higgsfield",
        "kling",
        "magnific",
        "heygen",
        "pika",
        "pika-api",
        "pollo",
        "pollo-cli",
        "pixverse",
        "runway",
        "tobyflow",
    ]
)
def backend(request, monkeypatch):
    from twat_genai import get_backend

    monkeypatch.setenv("TOBYFLOW_MCP_KEY", "test-token")
    return get_backend(request.param)


def test_missing_executable_names_login(child, backend, monkeypatch):
    monkeypatch.setattr(_mcp.shutil, "which", lambda exe: None)
    with pytest.raises(BackendError, match=backend.exe + ".*(sign in|login)"):
        backend.models()
    child.assert_not_called()


def test_dry_runs_are_offline_for_every_operation(child, backend, wire):
    from twat_genai import generate

    for op in backend.operations:
        result = generate(
            op,
            "test",
            backend=backend.name,
            images=["https://example.test/a.png"] if op.startswith("i") else [],
            dry_run=True,
        )
        assert result.raw["payload"][0] == backend.exe
    child.assert_not_called()
    assert not wire.requests


@pytest.mark.parametrize("failure", ["nonzero", "timeout"])
def test_failed_submission_is_not_replayed(child, backend, failure):
    _secrets.SECRETS.add("test-token")
    if failure == "timeout":
        child.side_effect = subprocess.TimeoutExpired([], 5, output=b'{"id":"abc","token":"test-token"')
    else:
        child.return_value = subprocess.CompletedProcess([], 1, '{"id":"abc"}', "test-token")
    args = [backend.exe, "submit"]
    if backend.name == "tobyflow":
        args.append('{"runner_id":"browser"}')
    if failure == "timeout":
        with pytest.raises(BackendError, match="accepted") as error:
            backend.submit(args)
        assert "abc" in str(error.value) and "test-token" not in str(error.value)
    else:
        data = backend.submit(args)
        assert data["id"] == "abc" and data["command_error"] == "***"
    child.assert_called_once()


def test_lookup_when_timed_out_keeps_job(child, backend):
    from twat_genai import query

    token = ("t2v" if backend.name == "heygen" else "t2i") + ":abc"
    child.side_effect = subprocess.TimeoutExpired([], 1)
    result = query(backend.name, token)
    assert result.job_id == token and not result.files
    assert child.call_count == 5


def test_failed_download_keeps_job(child, backend, wire):
    import httpx

    from twat_genai import query

    token = ("t2v" if backend.name == "heygen" else "t2i") + ":abc"
    url = "https://media.test/result"
    reply = {"status": "completed", "url": url}
    if backend.name == "kling":
        reply = {"ok": True, "body": {"status": "completed", "works": [{"url": url}]}}
    elif backend.name == "magnific":
        reply = {"allTerminal": True, "results": [{"status": "completed", "results": {"url": url}}]}
    elif backend.name == "heygen":
        reply = {"status": "completed", "video_url": url}
    child.return_value = answer(reply)
    wire.handler = lambda request: httpx.Response(404)
    with pytest.raises(BackendError, match=token) as error:
        query(backend.name, token)
    assert url in str(error.value)
    assert len(wire.requests) == 5
    child.assert_called_once()


def test_service_invalid_schema_cannot_run(child):
    from twat_genai.service import service

    child.return_value = answer([{"name": "create", "parameters": None}])
    with pytest.raises(BackendError, match="schema"):
        service("pika", "run", "create")
    child.assert_called_once()


def test_service_nonzero_after_submission_shows_id_once(child, capsys):
    from twat_genai.service import service

    child.side_effect = [
        answer([{"name": "create", "parameters": []}]),
        subprocess.CompletedProcess([], 1, '{"job_id":"abc"}', "failure"),
    ]
    with pytest.raises(BackendError, match="create failed"):
        service("pika", "run", "create")
    assert json.loads(capsys.readouterr().out) == {"job_id": "abc", "command_error": "failure"}
    assert child.call_count == 2


def test_service_response_collision_stops_before_discovery(child, tmp_path):
    from twat_genai.service import service

    path = tmp_path / "prior.json"
    path.write_text("previous")
    with pytest.raises(FileExistsError):
        service("pika", "run", "create", save_response=path)
    assert path.read_text() == "previous"
    child.assert_not_called()


@pytest.mark.parametrize("action", ["tools", "schema"])
def test_discovery_dry_run_starts_nothing(child, action, capsys):
    from twat_genai.service import service

    service("pika", action, "create" if action == "schema" else None, dry_run=True)
    child.assert_not_called()
    assert json.loads(capsys.readouterr().out) == ["mcx-pika", "--list", "--json"]


def test_paid_invalid_download_url_keeps_job(child):
    from twat_genai import generate

    child.side_effect = [answer({"job_id": "abc"}), answer({"status": "completed", "results": {"rawUrl": 123}})]
    with pytest.raises(BackendError, match="t2i:abc"):
        generate("t2i", "sky", backend="higgsfield")
    assert child.call_count == 2


def test_query_when_expired_then_does_not_download_preview(child, wire):
    from twat_genai import query

    child.return_value = answer({"status": "expired", "url": "https://media.test/preview"})
    with pytest.raises(BackendError, match="expired"):
        query("pika", "t2i:abc")
    assert not wire.requests
