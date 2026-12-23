# this_file: tests/test_mcp_refusals.py
"""Refused preparation never leads to a paid command, and replies never leak credentials or inputs."""

import json
import subprocess
from unittest.mock import Mock

import httpx
import pytest

from tests import test_mcp_status
from tests.conftest import Wire
from tests.test_mcp_status import PREVIEW, URL, reply
from twat_genai import BackendError, generate, query
from twat_genai.backends import _http, _io, _mcp_results
from twat_genai.backends._secrets import compact, redact_reply
from twat_genai.service import service

child = test_mcp_status.child
DONE = {"status": "completed", "url": URL}
LEAK = {"access_token": "LEAKME", "email": "me@x.test", "nextPageToken": "page2"}


def prepare(extra: dict) -> dict:
    return _mcp_results.decode(json.dumps({"media_id": "m", **extra}), "mcx-higgsfield", kind="preparation")


@pytest.mark.parametrize("field", ["message", "code", "reason", "detail", "note"])
@pytest.mark.parametrize(
    "words",
    [
        "error:quota_exceeded",
        "upload-failed",
        "UPLOAD_FAILED",
        "Error:insufficient-credits",
        "insufficient_credits",
        "Upload\nfailed",
        "Upload\tfailed",
        "request_id=1;failed",
        "Error:cat.png",
        "upload-failed:cat.png",
        "failed:https://media.test/a.png",
        "https://media.test/a.png;upload-failed",
    ],
)
def test_preparation_when_refused_in_one_word_then_never_pay(child: Mock, field: str, words: str) -> None:
    child.side_effect = [reply({"media_id": "stale", field: words}), reply({"job_id": "paid"})]
    with pytest.raises(BackendError):
        generate("i2i", "cat", backend="higgsfield", images=[URL], wait=False)
    child.assert_called_once()


@pytest.mark.parametrize("words", ["upload-failed", "Upload\nfailed", "error:quota_exceeded"])
def test_preparation_when_text_block_refuses_then_stop(words: str) -> None:
    with pytest.raises(BackendError):
        prepare({"content": [{"type": "text", "text": words}]})


@pytest.mark.parametrize(
    "extra",
    [
        {"id": "upload-error-123"},
        {"assetId": "failed-7"},
        {"upload_key": "in/error-1"},
        {"file": "error.png"},
        {"accessURL": "https://media.test/failed-error.png"},
        {"ids": ["upload-error-1"]},
        {"sign": "https://media.test/upload/my_error.png?signature=failed"},
        {"message": "Uploaded my_error.png to https://media.test/failed"},
        {"tags": ["a failed experiment"]},
        {"captions": ["no error detected"]},
        {"meta": {"keywords": ["error", "failed test"]}},
    ],
)
def test_preparation_when_field_names_or_describes_then_accept(extra: dict) -> None:
    assert prepare(extra)["media_id"] == "m"


@pytest.mark.parametrize(
    "extra",
    [
        {"id": "Upload failed"},
        {"id": "failed"},
        {"message": "my_error.png: upload_failed"},
        {"message": "failed: https://media.test/a.png"},
        {"messages": ["Upload failed"]},
        {"errorMessages": ["upload-failed"]},
        {"items": ["Upload failed"]},
        {"tags": [{"status": "failed"}]},
        {"tags": ["fine", {"message": "upload-failed"}]},
    ],
)
def test_preparation_when_refusal_is_in_a_name_or_list_then_stop(extra: dict) -> None:
    with pytest.raises(BackendError):
        prepare(extra)


def test_preparation_when_whole_reply_is_a_refusal_list_then_stop() -> None:
    with pytest.raises(BackendError):
        _mcp_results.decode('["Upload failed"]', "mcx-higgsfield", kind="preparation")


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(LEAK),
        json.dumps({"content": [{"text": json.dumps(LEAK)}]}),
        json.dumps({"a": json.dumps({"b": json.dumps(LEAK)})}),
        str(LEAK),
        '{"nextPageToken":"page2","email":"me@x.test","access_token":"LEAKME and the rest was cut',
        '{"nextPageToken":"page2","email":"me@x.test","password":"a\\"LEAKME"}',
    ],
)
def test_reply_when_credentials_are_nested_or_cut_then_hide_them(text: str) -> None:
    for shown in (redact_reply(text), str(BackendError(text)), str(compact({"error": [text]}))):
        assert "LEAKME" not in shown and "x.test" not in shown and "page2" in shown


def test_query_when_stderr_has_credentials_then_hide_everywhere(child: Mock) -> None:
    child.return_value = subprocess.CompletedProcess([], 1, json.dumps(DONE), json.dumps(LEAK))
    result = query("higgsfield", "t2i:J")
    assert result.files and "LEAKME" not in str(result.raw) and "x.test" not in str(result.raw)
    assert "page2" in str(result.raw["failures"])


def test_service_when_stderr_has_credentials_then_print_none(child: Mock, capsys: pytest.CaptureFixture[str]) -> None:
    text = {"type": "text", "text": f"Account: {json.dumps(LEAK)}"}
    child.side_effect = [
        reply([{"name": "create", "parameters": []}]),
        subprocess.CompletedProcess([], 1, json.dumps({"job_id": "J", "content": [text]}), json.dumps(LEAK)),
    ]
    with pytest.raises(BackendError) as error:
        service("pika", "run", "create")
    captured = capsys.readouterr()
    shown = captured.out + captured.err + str(error.value)
    assert "LEAKME" not in shown and "x.test" not in shown and '"J"' in shown and "page2" in shown


def test_http_when_error_has_credentials_then_hide_them(wire: Wire) -> None:
    wire.handler = lambda request: httpx.Response(401, text=json.dumps(LEAK))
    with pytest.raises(BackendError) as read_error:
        _http.read("https://x.example/a", lambda response: response)
    # The cut falls inside the token, so it has no closing quote.
    wire.handler = lambda request: httpx.Response(401, text='{"access_token":"' + "LEAKME" * 1000 + '"}')
    with pytest.raises(BackendError) as long_error:
        _http.post("https://x.example/a", headers={})
    wire.handler = lambda request: httpx.Response(200, text=json.dumps([LEAK]))
    with pytest.raises(BackendError) as submit_error:
        _http.submit_json("https://x.example/a", headers={})
    for error in (read_error, long_error, submit_error):
        assert "LEAKME" not in str(error.value) and "x.test" not in str(error.value)
    assert "page2" in str(read_error.value) and "page2" in str(submit_error.value)


def test_read_answer_when_text_has_credentials_then_hide_them() -> None:
    response = httpx.Response(200, text=json.dumps(LEAK), headers={"content-type": "text/plain"})
    with pytest.raises(BackendError) as error:
        _io.read_answer(response)
    assert "LEAKME" not in str(error.value) and "x.test" not in str(error.value)


INPUTS = [{field: PREVIEW} for field in ("image", "image_url", "imageUrl")] + [{"images": [PREVIEW]}]
FAILED_RESULTS = [
    {"output": {"status": "failed", "error": "policy"}},
    {"results": [{"error": "policy"}]},
    {"output": {"results": [{"status": "failed", "error": "policy"}]}},
]


@pytest.mark.parametrize("inputs", INPUTS)
@pytest.mark.parametrize("failed", FAILED_RESULTS)
def test_query_when_result_failed_then_never_save_the_input(
    child: Mock, inputs: dict, failed: dict, wire: Wire
) -> None:
    child.return_value = reply({"status": "completed", **inputs, **failed})
    with pytest.raises(BackendError, match=r"i2i:J[\s\S]*policy"):
        query("higgsfield", "i2i:J")
    assert not wire.requests


@pytest.mark.parametrize("field", ["url", "output", "output_url"])
def test_query_when_only_a_side_result_failed_then_save_output_not_input(child: Mock, field: str) -> None:
    child.return_value = reply(
        {"status": "completed", "image_url": PREVIEW, field: URL, "result": {"status": "failed", "error": "thumbnail"}}
    )
    assert query("higgsfield", "i2i:J").urls == (URL,)
