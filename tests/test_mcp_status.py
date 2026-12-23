# this_file: tests/test_mcp_status.py
"""Only confirmed results can be published, including the good parts of failed batches."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tests.conftest import PNG, Wire
from twat_genai import BackendError, MediaRequest, MediaResult, generate, get_backend, query
from twat_genai.backends import _http, _mcp

URL = "https://media.test/done.png"
PREVIEW = "https://media.test/preview.png"


@pytest.fixture
def child(monkeypatch: pytest.MonkeyPatch, wire: Wire) -> Mock:
    process = Mock()
    monkeypatch.setattr(_mcp, "_execute", process)
    monkeypatch.setattr("shutil.which", lambda exe: exe)
    monkeypatch.setattr(_http, "time", Mock(monotonic=Mock(side_effect=range(100))))
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    return process


def reply(data: object, code: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, json.dumps(data), "")


def assert_partial(result: MediaResult, reason: str) -> str:
    assert result.files == (Path("result.png"),) and result.files[0].read_bytes() == PNG
    assert result.urls == (URL,)
    failures = result.raw["failures"]
    assert isinstance(failures, list)
    message = "\n".join(failures)
    assert reason in message
    return message


@pytest.mark.parametrize(
    ("backend", "failure", "code"),
    [
        ("magnific", {"success": False}, 0),
        ("magnific", {}, 1),
        ("magnific", {}, 0),
        ("higgsfield", {"ok": False, "media_id": "stale"}, 0),
        ("higgsfield", {"status": "failed", "media_id": "stale"}, 0),
    ],
)
def test_generate_when_reference_failed_then_no_submission(child: Mock, backend: str, failure: dict, code: int) -> None:
    rows = [{"status": "completed" if code else "failed", "identifier": "stale"}]
    child.side_effect = [reply({**failure, "results": rows}, code), reply({"job_id": "paid"})]
    with pytest.raises(BackendError, match="exited 1" if code else "failed"):
        generate("i2i", "cat", backend=backend, images=[URL], wait=False)
    child.assert_called_once()


@pytest.mark.parametrize("field", ["creation", "creations", "uploads", "results"])
def test_generate_when_reference_row_refused_then_ignore_identifier(child: Mock, field: str) -> None:
    row = {"ok": False, "reason": "denied", "identifier": "stale"}
    child.side_effect = [reply({field: row if field == "creation" else [row]}), reply({"job_id": "paid"})]
    with pytest.raises(BackendError, match="denied"):
        generate("i2i", "cat", backend="magnific", images=[URL], wait=False)
    child.assert_called_once()


@pytest.mark.parametrize("stage", ["schema", "quote"])
def test_generate_when_pollo_prerequisite_refused_then_stop(child: Mock, stage: str) -> None:
    fields = [{"name": name} for name in ("brand", "model", "input")]
    schema = {"items": [{"name": "pollo--generate-image", "parameters": fields}]}
    quote = {"discountCost": 1}
    (schema if stage == "schema" else quote).update(ok=False, results=[{"status": "failed"}])
    child.side_effect = [reply(schema), reply({"credit": {"availableCredits": 5}}), reply(quote), reply({"id": "paid"})]
    with pytest.raises(BackendError, match="failed"):
        generate("t2i", "cat", backend="pollo", wait=False)
    assert child.call_count == (1 if stage == "schema" else 3)


@pytest.mark.parametrize("failure", [{"success": False}, {"status": "failed"}])
def test_generate_when_text_refuses_structured_reference_then_stop(child: Mock, failure: dict) -> None:
    refusal = {"type": "text", "text": json.dumps({**failure, "message": "insufficient credits"})}
    upload = {"structuredContent": {"identifier": "stale"}, "content": [refusal]}
    child.side_effect = [reply(upload), reply({"job_id": "paid"})]
    with pytest.raises(BackendError, match="insufficient credits"):
        generate("i2i", "cat", backend="magnific", images=[URL], wait=False)
    child.assert_called_once()


@pytest.mark.parametrize("name", ["pollo", "pollo-cli"])
def test_pollo_when_nested_states_then_wait_for_all(
    child: Mock, name: str, wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = get_backend(name)
    monkeypatch.setattr(backend, "build", lambda *_: [backend.exe, "create"])
    child.side_effect = [
        reply({"taskId": "t"}),
        *(reply({"generations": [{"status": state, "url": PREVIEW}]}) for state in ("waiting", "processing")),
        reply({"generations": [{"status": "succeed", "url": URL}]}),
    ]
    assert backend.generate(MediaRequest("t2i", "test")).urls == (URL,)
    assert len(wire.requests) == 1 and child.call_count == 4


@pytest.mark.parametrize(("backend", "word"), [("runway", "THROTTLED"), ("heygen", "rendering"), ("higgsfield", "new")])
def test_query_when_unknown_then_names_status_and_ignores_url(child: Mock, backend: str, word: str, wire: Wire) -> None:
    child.return_value = reply({"status": word, "url": PREVIEW})
    result = query(backend, "t2v:42")
    assert result.job_id == "t2v:42" and result.raw["status"] == word
    assert not result.files and not wire.requests
    child.assert_called_once()


def test_generate_when_rendering_then_only_final_url(child: Mock, wire: Wire) -> None:
    child.side_effect = [
        reply({"video_id": "v"}),
        reply({"status": "generating", "url": PREVIEW}),
        reply({"status": "done", "url": URL}),
    ]
    assert generate("t2v", "waves", backend="heygen").urls == (URL,)
    assert child.call_count == 3 and len(wire.requests) == 1


@pytest.mark.parametrize("payload", [{"url": PREVIEW}, {"status": "rendering", "url": PREVIEW}])
def test_submit_without_id_requires_completed_state(child: Mock, wire: Wire, payload: dict) -> None:
    child.return_value = reply(payload)
    with pytest.raises(BackendError, match="accepted"):
        generate("t2v", "waves", backend="heygen")
    assert not wire.requests
    child.assert_called_once()


def test_query_when_no_status_then_retry_and_report_unreadable(child: Mock, wire: Wire) -> None:
    child.return_value = reply({"url": PREVIEW})
    result = query("runway", "t2i:42")
    assert result.job_id == "t2i:42" and result.raw["status"] == "unreadable"
    assert not wire.requests and child.call_count == _http.JOB_ATTEMPTS


@pytest.mark.parametrize(
    ("backend", "answer"),
    [
        ("higgsfield", {"structuredContent": {"success": False, "message": "insufficient credits"}}),
        ("higgsfield", {"success": False, "message": "insufficient credits", "content": None}),
        (
            "higgsfield",
            {"success": False, "message": "insufficient credits", "structuredContent": "bad", "content": None},
        ),
        ("higgsfield", {"ok": False, "message": "insufficient credits", "content": 1}),
        ("higgsfield", {"ok": False, "message": "insufficient credits", "content": [{"type": "text"}]}),
        ("higgsfield", {"structuredContent": {"ok": False, "message": "insufficient credits"}, "content": None}),
        ("higgsfield", {"structuredContent": {"ok": False, "message": "insufficient credits"}}),
        ("higgsfield", {"content": [{"type": "text", "text": '{"ok":false,"message":"insufficient credits"}'}]}),
        ("kling", {"ok": True, "body": {"success": False, "reason": "insufficient credits"}}),
    ],
)
def test_query_when_structured_refusal_then_report_reason_once(
    child: Mock, backend: str, answer: dict, wire: Wire
) -> None:
    child.return_value = reply(answer)
    with pytest.raises(BackendError, match="insufficient credits"):
        query(backend, "t2i:one")
    child.assert_called_once()
    assert not wire.requests


@pytest.mark.parametrize("content", [None, 42, "wrong", {}])
def test_query_when_malformed_content_then_keep_completed_media(child: Mock, content: object) -> None:
    child.return_value = reply({"content": content, "status": "completed", "url": URL})
    result = query("higgsfield", "t2i:one")
    assert result.urls == (URL,) and result.files[0].read_bytes() == PNG
    child.assert_called_once()


def test_query_when_one_failed_read_then_recovers(child: Mock, wire: Wire) -> None:
    child.side_effect = [reply({}, 1), reply({"url": PREVIEW}), reply({"status": "SUCCEEDED", "url": URL})]
    assert query("runway", "t2i:42").urls == (URL,)
    assert len(wire.requests) == 1 and child.call_count == 3


@pytest.mark.parametrize("backend", ["higgsfield", "magnific", "pollo", "pollo-cli"])
@pytest.mark.parametrize("resume", [False, True])
def test_partial_batch_saves_and_reports_failure(
    child: Mock, backend: str, resume: bool, monkeypatch: pytest.MonkeyPatch, wire: Wire
) -> None:
    failed = {"status": "failed", "reason": "policy", "url": PREVIEW}
    done = {"status": "completed", "results": {"url": URL}}
    ids = "one,two"
    if backend == "magnific":
        replies = [reply({"allTerminal": True, "results": [failed, done]})]
    elif backend.startswith("pollo"):
        ids = "one"
        replies = [reply({"generations": [failed, done]})]
    else:
        replies = [reply(failed), reply(done)]
    adapter = get_backend(backend)
    monkeypatch.setattr(adapter, "build", lambda *_: [adapter.exe, "submit"])
    child.side_effect = replies if resume else [reply({"job_ids": ids.split(",")}), *replies]
    token = "t2i:" + ids
    if resume:
        result = adapter.query(token, output=Path("result.png"))
    else:
        result = adapter.generate(MediaRequest("t2i", "test", output=Path("result.png")))
    message = assert_partial(result, "policy")
    assert ("one failed" if backend == "higgsfield" else f"{ids} item 1 failed") in message
    assert [str(r.url) for r in wire.requests] == [URL]


def test_kling_partial_reports_failure(child: Mock) -> None:
    child.return_value = reply({"ok": True, "body": {"status": "partial_completed", "works": [{"url": URL}]}})
    result = query("kling", "t2i:1")
    assert result.files and "partially" in str(result.raw["failures"])


@pytest.mark.parametrize(("name", "expected"), [("higgsfield", 300), ("pollo-cli", 300), ("heygen", 120)])
def test_submission_timeout_only_applies_to_paid_command(
    child: Mock, name: str, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = get_backend(name)
    monkeypatch.setattr(backend, "build", lambda req, params: [backend.exe, *params])
    child.return_value = reply({"job_id": "abc"})
    for params, limit in (({}, expected), ({"submit_timeout": 2000}, 2000)):
        backend.generate(MediaRequest("t2v", "p", params={"wait": False, **params}))
        assert child.call_args.kwargs["timeout"] == limit and child.call_args.args[0] == [backend.exe]


@pytest.mark.parametrize("value", [0, -1, True, "nan", None, 10**400])
def test_invalid_submit_timeout_rejected_offline(child: Mock, value: object) -> None:
    with pytest.raises(BackendError, match="submit_timeout"):
        generate("t2i", "test", backend="higgsfield", submit_timeout=value)
    child.assert_not_called()


def pixverse_preflight() -> list[subprocess.CompletedProcess[str]]:
    return [reply({"capability": {"parameters": {"prompt": {"flag": "--prompt"}}}}), reply({"credits": {"total": 3}})]


def test_pixverse_when_outcome_unknown_then_reuse_actual_key(child: Mock) -> None:
    child.side_effect = [*pixverse_preflight(), subprocess.TimeoutExpired([], 1)]
    with pytest.raises(BackendError, match="accepted") as error:
        generate("t2i", "test", backend="pixverse")
    command = child.call_args.args[0]
    key = command[command.index("--idempotency-key") + 1]
    assert key in str(error.value) and child.call_count == 3
    assert child.call_args.kwargs["timeout"] == 720
    child.side_effect = [*pixverse_preflight(), reply({"image_id": 77})]
    assert generate("t2i", "test", backend="pixverse", wait=False, idempotency_key=key, timeout=800).job_id == "t2i:77"
    assert key in child.call_args.args[0] and child.call_args.kwargs["timeout"] == 920


@pytest.mark.parametrize("key", ["", " ", "--flag", 123])
def test_pixverse_invalid_key_rejected_before_discovery(child: Mock, key: object) -> None:
    with pytest.raises(BackendError, match="idempotency_key"):
        generate("t2i", "test", backend="pixverse", idempotency_key=key)
    child.assert_not_called()


def test_failed_submission_with_id_returns_token_and_reason(child: Mock) -> None:
    child.return_value = reply({"status": "failed", "job_id": "abc", "reason": "policy"})
    result = generate("t2i", "test", backend="higgsfield", wait=False)
    assert result.job_id == "t2i:abc" and not result.files
    assert "policy" in "\n".join(result.raw["failures"])
    child.assert_called_once()


@pytest.mark.parametrize("backend", ["pixverse", "higgsfield"])
@pytest.mark.parametrize("outer", ["failed", "rendering"])
def test_query_outer_state_prevents_nested_preview(child: Mock, backend: str, outer: str | dict, wire: Wire) -> None:
    child.return_value = reply({"status": outer, "data": {"status": "completed", "url": PREVIEW}})
    if outer == "failed":
        with pytest.raises(BackendError, match="failed"):
            query(backend, "t2i:abc")
    else:
        assert query(backend, "t2i:abc").raw["status"] == outer
    assert not wire.requests


def test_query_when_batch_has_failed_output_then_save_later_media(child: Mock, wire: Wire) -> None:
    child.side_effect = [
        reply({"status": "failed", "reason": "policy"}),
        reply({"status": "completed", "url": URL + "?unavailable"}),
        reply({"status": "completed", "url": URL}),
    ]
    wire.handler = lambda request: httpx.Response(404 if request.url.query else 200, content=PNG)
    with pytest.raises(BackendError, match="policy") as error:
        query("higgsfield", "t2i:a,b,c", output="result.png")
    assert "unavailable" in str(error.value) and "result-2.png" in str(error.value)
    assert Path("result-2.png").read_bytes() == PNG


@pytest.mark.parametrize("verb", ["generate", "query"])
def test_cli_when_failed_and_running_then_save_completed_and_exit(
    child: Mock, verb: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    from twat_genai.__main__ import main

    args = ["query", "higgsfield", "t2i:a,b,c"]
    responses = []
    if verb == "generate":
        args = ["generate", "t2i", "--backend", "higgsfield", "--prompt", "test", "--params", '{"timeout":0}']
        responses.append(reply({"job_ids": ["a", "b", "c"]}))
    child.side_effect = [
        *responses,
        reply({"status": "failed", "reason": "policy"}),
        reply({"status": "queued"}),
        reply({"status": "done", "url": URL}),
    ]
    monkeypatch.setattr(sys, "argv", ["twat-genai", *args, "--output", "result.png"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1 and Path("result.png").read_bytes() == PNG
    message = capsys.readouterr().err
    assert all(s in message for s in ("t2i:a,b,c", "policy", "queued", "result.png"))


def test_query_when_one_tile_times_out_then_save_other(child: Mock) -> None:
    def execute(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "first" in args:
            raise subprocess.TimeoutExpired(args, 1)
        path = Path(args[-1]) / "tile.png"
        path.write_bytes(PNG)
        return reply([{"path": str(path)}])

    child.side_effect = execute
    token = "t2i:oc:first?project=p&size=4k,oc:second?project=p&size=4k"
    result = query("tobyflow", token, output="result.png")
    assert result.job_id == "t2i:oc:first?project=p&size=4k"
    assert result.files == (Path("result.png"),) and result.files[0].read_bytes() == PNG


@pytest.mark.parametrize(("name", "field"), [("pollo", "generations"), ("magnific", "results")])
@pytest.mark.parametrize("outer", [{"status": "completed"}, {"error": "partial failure"}])
def test_immediate_batch_saves_only_confirmed_rows(
    name: str, field: str, outer: str | dict, child: Mock, wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = get_backend(name)
    monkeypatch.setattr(backend, "build", lambda *_: [backend.exe, "submit"])
    rows = [{"status": "completed", "url": URL}, {"status": "failed", "reason": "policy", "url": PREVIEW}]
    child.return_value = reply({**outer, field: rows})
    result = backend.generate(MediaRequest("t2i", "test", output=Path("result.png")))
    assert "item 2 failed" in assert_partial(result, "policy")
    assert [str(r.url) for r in wire.requests] == [URL]
    child.assert_called_once()


@pytest.mark.parametrize(
    "extra",
    [
        {"structuredContent": {"message": "policy"}},
        {"content": [{"type": "text", "text": '{"message":"policy"}'}]},
        {"content": [{"type": "text", "text": "Not signed in"}]},
        {"content": None},
    ],
)
def test_query_when_outer_batch_refused_then_save_completed_rows(child: Mock, extra: dict, wire: Wire) -> None:
    rows = [{"status": "failed", "reason": "policy"}, {"status": "completed", "url": URL}]
    child.return_value = reply({"success": False, "allTerminal": True, "results": rows, **extra})
    result = query("magnific", "t2i:one,two", output="result.png")
    assert "item 1 failed" in assert_partial(result, "policy")
    assert [str(r.url) for r in wire.requests] == [URL]
    child.assert_called_once()


def test_magnific_query_error_with_completed_rows(child: Mock, wire: Wire) -> None:
    child.return_value = reply(
        {
            "allTerminal": True,
            "error": "partial failure",
            "results": [{"status": "failed"}, {"status": "completed", "url": URL}],
        }
    )
    result = query("magnific", "t2i:a,b", output="result.png")
    assert "item 1 failed" in assert_partial(result, "partial failure")
    assert len(wire.requests) == 1


@pytest.mark.parametrize("wrapped", [False, True])
def test_cli_when_batch_reports_failure_then_save_completed_and_exit(
    child: Mock, wrapped: bool, wire: Wire, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    from twat_genai.__main__ import main

    rows = [{"status": "failed", "reason": "policy"}, {"status": "completed", "url": URL}]
    batch = {"allTerminal": True, "results": rows}
    payload = (
        {"ok": False, "message": "one failure", "structuredContent": batch} if wrapped else {"success": False, **batch}
    )
    child.return_value = reply(payload)
    monkeypatch.setattr(sys, "argv", ["twat-genai", "query", "magnific", "t2i:one,two", "--output", "result.png"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert Path("result.png").read_bytes() == PNG and [str(r.url) for r in wire.requests] == [URL]
    message = capsys.readouterr().err
    assert "policy" in message and "result.png" in message
    if wrapped:
        assert "one failure" in message
    child.assert_called_once()


def test_query_when_item_refused_then_only_save_its_completed_sibling(child: Mock, wire: Wire) -> None:
    refused = {"ok": False, "reason": "denied", "status": "completed", "url": PREVIEW}
    child.return_value = reply({"results": [refused, {"status": "completed", "url": URL}]})
    result = query("magnific", "t2i:one,two", output="result.png")
    assert "item 1 failed" in assert_partial(result, "denied")
    assert [str(r.url) for r in wire.requests] == [URL]


def test_query_when_only_batch_reports_failure_then_still_report_it(child: Mock) -> None:
    batch = {"ok": False, "message": "partial failure", "results": [{"status": "completed", "url": URL}]}
    child.return_value = reply({"structuredContent": batch})
    result = query("magnific", "t2i:one", output="result.png")
    assert_partial(result, "partial failure")


def test_pollo_when_unreadable_sibling_does_not_hide_explicit_failure(child: Mock) -> None:
    child.return_value = reply(
        {"generations": [{}, {"status": "failed", "reason": "policy"}, {"status": "succeed", "url": URL}]}
    )
    result = query("pollo", "t2i:abc", output="result.png")
    assert "item 2 failed" in assert_partial(result, "policy")


@pytest.mark.parametrize(
    ("backend", "field"),
    [("magnific", "results"), ("pollo-cli", "generations"), ("pixverse", "data"), ("tobyflow", "images")],
)
def test_query_mixed_envelope_only_publishes_successes(
    child: Mock, wire: Wire, backend: str, field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOBYFLOW_MCP_KEY", "sample-key")
    rows = [{"status": "completed", "url": URL}, {"status": "failed", "url": PREVIEW, "reason": "policy"}]
    payload = {"status": "completed", field: rows, "url": PREVIEW}
    if backend == "magnific":
        payload = {"isError": True, "structuredContent": payload}
    child.return_value = reply(payload, int(backend in ("magnific", "pollo-cli")))
    result = query(backend, "t2i:abc", output="result.png")
    message = assert_partial(result, "policy")
    assert [str(r.url) for r in wire.requests] == [URL]
    assert "item 2 failed" in message and "item 3" not in message
    child.assert_called_once()


@pytest.mark.parametrize(
    "answer", [{"status": "failed", "job_id": "one", "error": "policy"}, {"status": "failed", "id": "one"}]
)
@pytest.mark.parametrize("backend", ["higgsfield", "magnific", "runway"])
def test_query_when_job_failed_and_names_itself_then_raise(child: Mock, backend: str, answer: dict) -> None:
    child.return_value = reply(answer)
    with pytest.raises(BackendError, match="t2i:one"):
        query(backend, "t2i:one")


def test_generate_when_upload_name_contains_error_then_continue(child: Mock) -> None:
    child.side_effect = [
        reply({"identifier": "ref", "url": "https://media.test/error.png", "file_name": "failed-error.png"}),
        reply({"job_id": "one"}),
    ]
    result = generate("i2i", "cat", backend="magnific", images=["https://media.test/error.png"], wait=False)
    assert result.job_id == "i2i:one"
