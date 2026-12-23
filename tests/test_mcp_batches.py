# this_file: tests/test_mcp_batches.py
"""Batch replies keep every paid job and report each outcome once."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests import test_mcp_status
from tests.conftest import PNG
from tests.test_mcp_status import URL, reply
from twat_genai import BackendError, MediaRequest, query
from twat_genai.backends import _flow, _mcp_results
from twat_genai.backends._mcp_jobs import _unfinished
from twat_genai.backends._secrets import compact, redact, redact_reply
from twat_genai.backends.higgsfield import HiggsfieldBackend
from twat_genai.backends.tobyflow import TobyFlowBackend
from twat_genai.service import service

child = test_mcp_status.child
DONE = {"status": "completed", "url": URL}


def test_job_ids_when_rows_use_different_fields_then_keep_all() -> None:
    rows = [{"job_id": "a", "status": "running"}, {"id": "b", "status": "running"}]
    assert _mcp_results.job_ids({"jobs": rows}, fallback=False) == ["a", "b"]


@pytest.mark.parametrize(
    ("answer", "left"),
    [
        ({"allTerminal": False, "results": [DONE, {"identifier": "a", "status": "running"}]}, "a"),
        ({"results": [{"identifier": "a", **DONE}]}, "b"),
        ({"results": [{"identifier": "b", **DONE}]}, "a"),
        ({"results": [{"identifier": "a", **DONE}, {"identifier": "b", "status": "running"}]}, "b"),
    ],
)
def test_batch_when_one_job_is_unfinished_then_keep_it(child: Mock, answer: dict, left: str) -> None:
    child.return_value = reply(answer)
    result = query("magnific", "t2i:a,b")
    assert result.files and result.job_id
    assert result.job_id.partition("#")[0] == f"t2i:{left}"


@pytest.mark.usefixtures("child")
def test_submission_when_already_finished_then_need_no_query(tmp_path: Path) -> None:
    result = HiggsfieldBackend()._collect(MediaRequest("t2i", "cat", output=tmp_path / "x"), ["J"], None, dict(DONE))
    assert result.files and result.job_id is None and "failures" not in result.raw


def test_failed_output_is_not_saved_as_a_result(child: Mock) -> None:
    child.return_value = reply({"status": "completed", "data": {"results": [{"status": "failed", "url": URL}]}})
    with pytest.raises(BackendError, match="failed"):
        query("higgsfield", "t2i:J")


@pytest.mark.parametrize("extra", [[], [{"status": "failed", "reason": "policy"}]])
def test_flow_when_tiles_failed_then_download_the_finished_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[dict]
) -> None:
    saved = tmp_path / "tile.png"
    saved.write_bytes(PNG)
    download = Mock(return_value=saved)
    monkeypatch.setattr(_flow, "download", download)
    rows = [{"id": "a", "status": "failed"}, {"id": "b", "project": "p", "status": "completed"}, *extra]
    data = {"items": rows}
    params = {"engine": "oc", "count": len(rows), "download_resolution": "2k"}
    request = MediaRequest("t2i", "cat", output=tmp_path / "x", params=params)
    ids = TobyFlowBackend().ids(data, request)
    result = TobyFlowBackend()._collect(request, ids, None, data)
    download.assert_called_once()
    assert download.call_args.args[:3] == ("b", "2k", "p")
    assert len(result.files) == 1 and result.job_id is None and "'id': 'a'" in str(result.raw["failures"])


@pytest.mark.parametrize(
    "extra",
    [
        {"id": "upload-error-123"},
        {"prompt": "a failed experiment"},
        {"file_name": "my error.png"},
        {"metadata": {"caption": "no error detected"}},
    ],
)
def test_preparation_when_text_describes_the_input_then_accept(extra: dict) -> None:
    assert _mcp_results.decode(json.dumps({"media_id": "m", **extra}), "mcx-higgsfield", kind="preparation")


@pytest.mark.parametrize(
    "extra",
    [
        {"message": "Failed!"},
        {"content": [{"type": "text", "text": "**Failed**  \n"}]},
        {"errorDescription": "Upload failed"},
        {"content": [{"type": "text", "text": "UNAUTHORIZED.401"}]},
        {"tags": [{"success": False}]},
    ],
)
def test_preparation_when_refused_then_stop(extra: dict) -> None:
    with pytest.raises(BackendError):
        _mcp_results.decode(json.dumps({"media_id": "old", **extra}), "mcx-higgsfield", kind="preparation")


def test_result_when_text_is_a_file_name_then_report_no_failure(child: Mock) -> None:
    child.return_value = reply({**DONE, "content": [{"type": "text", "text": "error.png"}]})
    assert "failures" not in query("higgsfield", "t2i:J").raw


def test_account_data_is_hidden_but_paging_tokens_are_not() -> None:
    row = {"email": "a@example.test", "accessToken": "demo", "token": "demo", "nextPageToken": "page2"}
    for shown in (json.dumps(compact(row)), redact_reply(json.dumps(row))):
        assert "example.test" not in shown and "demo" not in shown and "page2" in shown


def test_service_when_job_failed_then_print_reply_and_raise(child: Mock, capsys: pytest.CaptureFixture[str]) -> None:
    child.side_effect = [
        reply([{"name": "create", "parameters": []}]),
        reply({"status": "failed", "job_id": "abc", "reason": "policy"}),
    ]
    with pytest.raises(BackendError, match="create failed"):
        service("pika", "run", "create")
    assert "abc" in (out := capsys.readouterr().out) and "policy" in out


OTHER = {"status": "completed", "url": "https://media.test/other.png"}


@pytest.mark.parametrize(
    ("ids", "data"),
    [
        (["a"], {"tasks": [{"job_id": "a", "status": "running"}], "results": [{"job_id": "c", **DONE}]}),
        (["a"], {"tasks": [{"job_id": "a", "status": "running"}], "results": [{"id": "c", **DONE}]}),
        (["a", "b"], {"results": [{"job_id": "a", **DONE}, {"job_id": "c", **OTHER}]}),
    ],
)
@pytest.mark.usefixtures("child")
def test_submission_when_row_names_another_job_then_keep_ours(ids: list[str], data: dict, tmp_path: Path) -> None:
    result = HiggsfieldBackend()._collect(MediaRequest("t2i", "cat", output=tmp_path / "x"), ids, None, data)
    assert result.job_id
    assert result.job_id.partition("#")[0] == "t2i:" + ",".join(ids)


@pytest.mark.usefixtures("child")
def test_submission_when_rows_are_mixed_then_keep_order(tmp_path: Path) -> None:
    data = {"results": [dict(DONE), {"identifier": "b", **OTHER}]}
    request = MediaRequest("t2i", "cat", output=tmp_path / "x")
    result = HiggsfieldBackend()._collect(request, ["a", "b"], None, data)
    assert result.urls == (URL, OTHER["url"]) and result.job_id is None


def test_batch_when_a_finished_job_has_no_media_then_keep_it() -> None:
    states = _mcp_results.states_of(
        {"results": [{"identifier": "a", "status": "completed"}, {"identifier": "b", **DONE}]}, _mcp_results.COMPLETED
    )
    assert _unfinished("a,b", states) == ["a"]


def test_result_when_only_thumbnail_failed_then_save_media(child: Mock) -> None:
    child.return_value = reply({**DONE, "result": {"status": "failed", "error": "thumbnail"}})
    assert query("higgsfield", "t2i:a").urls == (URL,)


def test_job_ids_when_item_is_an_input_then_ignore_it() -> None:
    rows = [{"job_id": "J", "status": "running"}, {"id": "P", "type": "input", "status": "uploaded"}]
    assert _mcp_results.job_ids({"items": rows}, fallback=False) == ["J"]


def test_resume_token_is_not_redacted() -> None:
    assert redact('t2i:{"token":"J7"}') == 't2i:{"token":"J7"}'


def test_service_when_command_error_is_null_then_succeed(child: Mock) -> None:
    child.side_effect = [reply([{"name": "create", "parameters": []}]), reply({"command_error": None, **DONE})]
    service("pika", "run", "create")
