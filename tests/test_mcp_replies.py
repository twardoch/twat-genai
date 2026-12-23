# this_file: tests/test_mcp_replies.py
"""The same provider payload has different consequences before and after submission."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests import test_mcp_status
from tests.conftest import PNG, Wire
from tests.test_mcp_status import URL, reply
from twat_genai import BackendError, generate, list_models, query
from twat_genai.backends import _mcp, _mcp_results
from twat_genai.service import service

child = test_mcp_status.child

FAILED = {"status": "failed", "reason": "policy"}
DONE = {"status": "completed", "url": URL}
BATCH = {"success": False, "allTerminal": True, "results": [FAILED, DONE]}
ACCEPTED = {"job_id": "accepted"}
REFUSED = {"success": False, "message": "insufficient credits"}


def text(value: object) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(value)}]}


@pytest.mark.parametrize(
    ("payload", "listing", "preparation", "result"),
    [
        ([FAILED], True, False, False),
        ({"data": [{"success": False}]}, True, False, False),
        ({"identifier": "stale", "items": [FAILED]}, True, False, True),
        ({"message": "Not signed in", "structuredContent": {"identifier": "stale"}}, False, False, True),
        ([{"name": "pollo--generate-image", "ok": False, **FAILED, "parameters": []}], True, False, False),
        ({"credit": {"success": False, "availableCredits": 5}}, True, False, True),
        ({"capability": {"ok": False, "parameters": {"prompt": {"flag": "--prompt"}}}}, True, False, True),
        ({"results": [{"id": "gone", "status": "failed"}, {"id": "live"}]}, True, False, True),
        ({"structuredContent": ACCEPTED, "content": [{"type": "text", "text": None}]}, True, False, True),
        ({"structuredContent": ACCEPTED, **text({**FAILED, "job_id": "different"})}, False, False, True),
        ({"structuredContent": DONE, **text(FAILED)}, False, False, True),
        ({"results": [DONE, {"status": "running"}]}, True, True, True),
        ({**ACCEPTED, "results": [FAILED, DONE]}, True, False, True),
        ({"success": False, "results": [{"status": "failed", "identifier": "stale"}]}, False, False, True),
        ({"structuredContent": REFUSED}, False, False, False),
        ({**REFUSED, "content": None}, False, False, False),
        (BATCH, False, False, True),
        ({"error": "one failure", "allTerminal": True, "results": [FAILED, DONE]}, False, False, True),
        ({**BATCH, "structuredContent": {"message": "policy"}}, False, False, True),
        ({**BATCH, **text({"message": "policy"})}, False, False, True),
        ({**BATCH, "structuredContent": {"results": [], "message": "policy"}}, False, False, True),
        ({"structuredContent": {"models": [{"ok": False}]}}, True, False, True),
        (text([{"other": [{"error": "policy"}]}]), True, False, True),
        ({"content": [{"type": "text", "text": "Not signed in"}]}, False, False, False),
        ({"content": [{"type": "text", "text": "Insufficient credits"}]}, False, False, False),
        ({"structuredContent": {"ok": True}, **text(REFUSED)}, False, False, False),
        ({"structuredContent": {"ok": True}, "extra": [{"message": "Not signed in"}]}, True, False, True),
        ({"ok": True, "structuredContent": {"status": "done"}}, True, True, True),
    ],
)
def test_reply_kinds(payload: object, listing: bool, preparation: bool, result: bool) -> None:
    for kind, allowed in (("listing", listing), ("preparation", preparation), ("result", result)):
        if not allowed:
            with pytest.raises(BackendError):
                _mcp_results.decode(json.dumps(payload), "mcx-magnific", kind=kind)
            continue
        data = _mcp_results.decode(json.dumps(payload), "mcx-magnific", kind=kind)
        if isinstance(payload, list):
            assert data["items"] == payload
        if isinstance(payload, dict) and DONE in payload.get("results", []):
            assert DONE in data["results"]
        if kind == "result" and "accepted" in str(payload):
            assert "accepted" in _mcp_results.job_ids(data)


def test_command_kind_is_required() -> None:
    with pytest.raises(TypeError, match="kind"):
        _mcp.run(["mock"])


def test_query_rejects_empty_job_before_saved_marker(child: Mock) -> None:
    with pytest.raises(BackendError, match="Invalid"):
        query("higgsfield", "t2i:#saved=abc")
    child.assert_not_called()


def test_pixverse_catalogue_keeps_both_rows(child: Mock) -> None:
    child.return_value = reply({"results": [{"id": "gone", "status": "failed"}, {"id": "live"}]})
    assert list_models("pixverse") == [{"id": "gone"}, {"id": "live"}]


@pytest.mark.parametrize("balance", [{}, {"credits": {"total": True}}])
def test_pixverse_missing_balance_blocks_spending(child: Mock, balance: dict) -> None:
    child.side_effect = [
        reply({"capability": {"parameters": {"prompt": {"flag": "--prompt"}}}}),
        reply(balance),
        reply(ACCEPTED),
    ]
    with pytest.raises(BackendError, match="credit"):
        generate("t2i", "test", backend="pixverse", wait=False)
    assert child.call_count == 2


def test_service_writes_mixed_result_once(child: Mock) -> None:
    tool = "magnific--images-generate"
    paid = {**ACCEPTED, "results": [FAILED, DONE]}
    child.side_effect = [reply([{"name": tool, "parameters": [{"name": "prompt"}]}]), reply(paid)]
    path = Path("result.json")
    with pytest.raises(BackendError, match="failed"):
        service("magnific", "run", tool, '{"prompt":"cat"}', save_response=path)
    assert json.loads(path.read_text()) == paid
    assert child.call_count == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"structuredContent": ACCEPTED, **text({**FAILED, "job_id": "different"})},
        {"structuredContent": None, "content": [{"type": "text", "text": None}, *text(ACCEPTED)["content"]]},
        {"job_id": "accepted", "structuredContent": {"job_id": None}, **text(REFUSED)},
        {"structuredContent": {"job_ids": [None, "accepted", ""]}, **text(FAILED)},
    ],
)
def test_contradiction_retains_accepted_token(child: Mock, payload: dict) -> None:
    child.return_value = reply(payload)
    result = generate("t2i", "cat", backend="magnific", wait=False)
    assert result.job_id == "t2i:accepted"
    assert child.call_count == 1


@pytest.mark.parametrize(
    "payload",
    [
        {**BATCH, "structuredContent": {"results": [], "message": "policy"}},
        {"structuredContent": DONE, **text(FAILED)},
        {**FAILED, **text(DONE)},
        {"structuredContent": FAILED, **text(DONE)},
        {**FAILED, "data": [DONE]},
        {"data": BATCH},
        {"results": [FAILED], **text({"results": [DONE]})},
    ],
)
def test_result_saves_before_reporting_failure(child: Mock, payload: dict, wire: Wire) -> None:
    child.return_value = reply(payload)
    backend, token = ("magnific", "t2i:one,two") if "results" in payload else ("higgsfield", "t2i:one")
    result = query(backend, token, output="done.png")
    assert result.urls == (URL,) and Path("done.png").read_bytes() == PNG
    assert "policy" in str(result.raw["failures"])
    assert len(wire.requests) == child.call_count == 1


@pytest.mark.parametrize("backend", ["magnific", "pollo"])
def test_query_returns_only_unsaved_outputs_on_resume(child: Mock, backend: str, wire: Wire) -> None:
    second = {**DONE, "url": URL + "?second"}
    if backend == "magnific":
        token = "t2i:one,two"
        child.side_effect = [
            reply({"results": [DONE, {"status": "running"}], "allTerminal": False}),
            reply({"results": [DONE, second], "allTerminal": True}),
        ]
    else:
        token = "t2i:one"
        child.side_effect = [
            reply({"generations": [DONE, {"status": "running"}]}),
            reply({"generations": [DONE, second]}),
        ]
    first = query(backend, token)
    assert first.job_id and first.urls == (URL,) and first.files[0].read_bytes() == PNG
    if backend == "magnific":
        # Rows without names may change places, so the token keeps both jobs.
        assert first.job_id.startswith("t2i:one,two#saved=")
    last = query(backend, first.job_id)
    assert last.urls == (second["url"],) and not last.job_id
    assert len(wire.requests) == child.call_count == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"extra": [text({"ok": False})]},
        {"extra": [{"message": "Error: upload refused"}]},
        {"messages": ["Upload failed"]},
        {"content": [{"type": "text", "text": "Upload failed"}]},
        {"extra": [{"success": "false"}]},
        {"extra": [text({"nested": [{"error": "policy"}]})]},
        {"content": [{"type": "text", "text": "Failed to confirm"}]},
        {"content": [None]},
        {"content": [{"type": "text", "text": "{broken"}]},
        {"content": [{"type": "text", "text": "false"}]},
    ],
)
def test_confirmation_fails_closed(child: Mock, bad: dict, png_file: str) -> None:
    child.side_effect = [reply({"uploads": [{"media_id": "ref", "upload_url": URL}]}), reply(bad), reply(ACCEPTED)]
    with pytest.raises(BackendError):
        generate("i2i", "test", backend="higgsfield", images=png_file, wait=False)
    assert child.call_count == 2


@pytest.mark.parametrize("timeout", [True, False])
def test_preparation_diagnostics_override_stale_identifier(child: Mock, timeout: bool) -> None:
    import subprocess

    stale = reply({"identifier": "stale"})
    stale.stderr = "Not signed in" if not timeout else ""
    first = subprocess.TimeoutExpired([], 2, output=stale.stdout) if timeout else stale
    child.side_effect = [first, reply(ACCEPTED)]
    with pytest.raises(BackendError):
        generate("i2i", "test", backend="magnific", images=URL, wait=False)
    child.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        {"results": "bad", "structuredContent": {"results": [DONE]}},
        {"url": "https://media.test/preview", "structuredContent": DONE},
        {**DONE, "reports": None},
        {**DONE, "structuredContent": {"results": []}},
        {**DONE, "structuredContent": {"images": ["https://media.test/preview"]}},
    ],
)
def test_malformed_sibling_does_not_replace_finished_output(child: Mock, payload: dict) -> None:
    child.return_value = reply(payload)
    result = query("higgsfield", "t2i:one")
    assert result.urls == (URL,)
    child.assert_called_once()


def test_kling_keeps_completed_work(child: Mock) -> None:
    child.return_value = reply({"ok": True, "body": {"works": [DONE, FAILED]}})
    result = query("kling", "t2i:one")
    assert result.urls == (URL,) and "policy" in str(result.raw["failures"])


def test_submission_keeps_id_and_files_from_distinct_layers(child: Mock) -> None:
    child.return_value = reply({"id": "preview", "structuredContent": ACCEPTED, **text(DONE)})
    result = generate("t2i", "cat", backend="higgsfield", wait=False)
    assert result.job_id and result.job_id.partition("#")[0] == "t2i:accepted"
    assert result.urls == (URL,)
    child.assert_called_once()


def test_query_with_failed_status_and_returned_id_raises_with_token(child: Mock) -> None:
    child.return_value = reply({**ACCEPTED, **FAILED})
    with pytest.raises(BackendError, match=r"t2i:accepted.*policy"):
        query("higgsfield", "t2i:accepted")
    child.assert_called_once()


def test_result_merges_distinct_ids_and_completed_items(child: Mock) -> None:
    second = {**DONE, "url": URL + "?second"}
    child.return_value = reply({"job_id": "a", "structuredContent": {"job_id": "b"}, **text({"job_ids": ["c", "a"]})})
    result = generate("t2i", "cat", backend="magnific", wait=False)
    assert result.job_id == "t2i:a,b,c"
    child.return_value = reply({**DONE, "structuredContent": second, **text(DONE)})
    assert query("higgsfield", "t2i:one").urls == (URL, second["url"])


def test_mixed_jobs_skip_cumulative_outputs_and_refresh_signed_urls(child: Mock, wire: Wire) -> None:
    first = {**DONE, "id": "p1"}
    other = {**DONE, "url": URL + "?other"}
    second = {**DONE, "id": "p2", "url": URL + "?second"}
    child.side_effect = [
        reply({"generations": [first, {"status": "running"}]}),
        reply(other),
        reply({"generations": [{**first, "url": URL + "?renewed"}, second]}),
    ]
    partial = query("pollo", "t2i:a,b")
    assert partial.urls == (URL, other["url"]) and partial.job_id
    assert "https" not in partial.job_id
    result = query("pollo", partial.job_id)
    assert result.urls == (second["url"],) and not result.job_id
    assert child.call_args.args[0][-1] == "a" and len(wire.requests) == 3


def test_batch_with_only_some_rows_retains_missing_ids(child: Mock) -> None:
    child.return_value = reply({"results": [{"status": "running", "identifier": "b"}], "allTerminal": False})
    result = query("magnific", "t2i:a,b")
    assert result.job_id == "t2i:a,b"


def test_duplicate_reports_do_not_count_as_extra_results(child: Mock) -> None:
    report = {"allTerminal": True, "results": [DONE]}
    child.return_value = reply({**report, "structuredContent": report})
    result = query("magnific", "t2i:a")
    assert result.urls == (URL,) and "failures" not in result.raw


def test_clean_submission_does_not_claim_unreadable_status(child: Mock) -> None:
    child.return_value = reply(ACCEPTED)
    assert generate("t2i", "test", backend="higgsfield", wait=False).raw == ACCEPTED


@pytest.mark.parametrize("key", ["id", "job_id", "image_id"])
def test_acceptance_precedes_invalid_id_layer(child: Mock, key: str) -> None:
    from tests.test_mcp_status import pixverse_preflight

    child.side_effect = [*pixverse_preflight(), reply({key: "valid", **text({key: {"junk": 1}})})]
    result = generate("t2i", "cat", backend="pixverse", wait=False)
    assert result.job_id == "t2i:valid" and child.call_count == 3


def test_no_unknown_command_kind_reaches_child(child: Mock) -> None:
    with pytest.raises(ValueError):
        _mcp.run(["mock"], kind="typo")
    child.assert_not_called()


def test_refused_text_block_cannot_authorise_listing(child: Mock) -> None:
    child.return_value = reply({"content": [{"type": "text", "text": "[]", "ok": False, "reason": "denied"}]})
    with pytest.raises(BackendError, match="denied"):
        list_models("pixverse")
    child.assert_called_once()


@pytest.mark.parametrize("generic", [{"id": "preview"}, {"data": {"id": "preview"}}])
def test_explicit_handle_survives_generic_preview_identifier(child: Mock, generic: dict) -> None:
    child.return_value = reply({"success": False, **ACCEPTED, "structuredContent": generic})
    result = generate("t2i", "test", backend="magnific", wait=False)
    assert result.job_id == "t2i:accepted" and result.raw["failures"]
    child.assert_called_once()
