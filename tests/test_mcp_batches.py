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
from twat_genai.backends._secrets import compact, redact
from twat_genai.backends.higgsfield import HiggsfieldBackend
from twat_genai.backends.tobyflow import TobyFlowBackend
from twat_genai.service import service

child = test_mcp_status.child
DONE = {"status": "completed", "url": URL}


def test_job_ids_when_rows_use_different_fields_then_keep_all() -> None:
    rows = [{"job_id": "a", "status": "running"}, {"id": "b", "status": "running"}]
    assert _mcp_results.job_ids({"jobs": rows}) == ["a", "b"]


@pytest.mark.parametrize(
    ("answer", "left"),
    [
        ({"allTerminal": False, "results": [DONE, {"identifier": "a", "status": "running"}]}, "a"),
        ({"results": [{"identifier": "a", **DONE}]}, "b"),
        ({"results": [{"identifier": "b", **DONE}]}, "a"),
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


def test_flow_when_one_tile_failed_then_download_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = tmp_path / "tile.png"
    saved.write_bytes(PNG)
    download = Mock(return_value=saved)
    monkeypatch.setattr(_flow, "download", download)
    data = {"items": [{"id": "a", "project": "p", "status": "failed"}, {"id": "b", "status": "completed"}]}
    ids = _flow.tiles(data, "2k", None)
    request = MediaRequest("t2i", "cat", output=tmp_path / "x", params={"engine": "oc", "count": 2})
    result = TobyFlowBackend()._collect(request, ids, None, data)
    download.assert_called_once()
    assert download.call_args.args[:3] == ("b", "2k", "p")
    assert len(result.files) == 1 and result.job_id is None and "oc:a" in str(result.raw["failures"])


@pytest.mark.parametrize(
    "extra",
    [{"prompt": "a failed experiment"}, {"file_name": "my error.png"}, {"metadata": {"caption": "no error detected"}}],
)
def test_preparation_when_text_describes_the_input_then_accept(extra: dict) -> None:
    assert _mcp_results.decode(json.dumps({"media_id": "m", **extra}), "mcx-higgsfield", kind="preparation")


def test_preparation_when_verdict_has_punctuation_then_refuse() -> None:
    with pytest.raises(BackendError):
        _mcp_results.decode('{"media_id": "old", "message": "Failed!"}', "mcx-higgsfield", kind="preparation")


def test_result_when_text_is_a_file_name_then_report_no_failure(child: Mock) -> None:
    child.return_value = reply({**DONE, "content": [{"type": "text", "text": "error.png"}]})
    assert "failures" not in query("higgsfield", "t2i:J").raw


def test_account_data_is_hidden_but_paging_tokens_are_not() -> None:
    row = {"email": "a@example.test", "accessToken": "demo", "token": "demo", "nextPageToken": "page2"}
    for shown in (json.dumps(compact(row)), redact(json.dumps(row))):
        assert "example.test" not in shown and "demo" not in shown and "page2" in shown


def test_service_when_job_failed_then_print_reply_and_raise(child: Mock, capsys: pytest.CaptureFixture[str]) -> None:
    child.side_effect = [
        reply([{"name": "create", "parameters": []}]),
        reply({"status": "failed", "job_id": "abc", "reason": "policy"}),
    ]
    with pytest.raises(BackendError, match="create failed"):
        service("pika", "run", "create")
    assert "abc" in (out := capsys.readouterr().out) and "policy" in out
