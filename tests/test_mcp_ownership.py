# this_file: tests/test_mcp_ownership.py
"""The outermost row that names a requested job owns everything inside it."""

import itertools
import json
import subprocess
import time
from collections.abc import Callable
from unittest.mock import Mock

import pytest

from tests import test_mcp_status
from tests.conftest import Wire
from tests.test_mcp_matching import RUNNING, collect, done, pending
from tests.test_mcp_status import URL, reply
from twat_genai import BackendError, generate, query
from twat_genai.backends import _mcp_results
from twat_genai.backends._secrets import compact, redact, redact_reply

child = test_mcp_status.child
THUMBNAIL = {"status": "failed", "error": "thumbnail"}


def layers(kind: str, body: dict) -> dict:
    """Wrap a reply in the ways an MCP bridge may send it."""
    text = {"plain": None, "structured": None, "twice": json.dumps(body), "text": "1 of 2 ready"}[kind]
    if kind == "plain":
        return body
    return {"structuredContent": body, **({"content": [{"type": "text", "text": text}]} if text else {})}


LAYERS = ["plain", "structured", "twice", "text"]


# --- 2 and 5. Who owns a row ---


@pytest.mark.parametrize("kind", LAYERS)
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("wait", [True, False])
def test_generate_when_finished_reply_has_its_own_id_then_children_are_outputs(
    child: Mock, kind: str, count: int, wait: bool
) -> None:
    outputs = [{"id": f"o{i}", "url": done(f"o{i}")["url"]} for i in range(count)]
    child.return_value = reply(layers(kind, {"id": "J", "status": "completed", "results": outputs}))
    result = generate("t2i", "cat", backend="higgsfield", wait=wait)
    assert result.urls == tuple(o["url"] for o in outputs) and result.job_id is None and "failures" not in result.raw
    child.assert_called_once()


@pytest.mark.parametrize("backend", ["higgsfield", "magnific", "pika", "runway", "tobyflow", "pixverse"])
@pytest.mark.parametrize("handle", ["identifier", "job_id", "task_id", "taskId", "generation_id", "video_id", "id"])
def test_query_when_parent_names_our_job_then_child_handles_are_outputs(
    child: Mock, backend: str, handle: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOBYFLOW_MCP_KEY", "sample-key")
    child.return_value = reply({"job_id": "J", "status": "completed", "images": [{handle: "x", "url": URL}]})
    result = query(backend, "t2i:J")
    assert result.urls == (URL,) and result.job_id is None and "failures" not in result.raw


@pytest.mark.parametrize("rows", [[done("x")], [{"url": URL}]])
def test_query_when_parent_names_another_job_then_its_rows_are_not_ours(child: Mock, rows: list, wire: Wire) -> None:
    child.return_value = reply({"job_id": "c", "status": "completed", "results": rows})
    result = query("higgsfield", "t2i:a")
    assert result.job_id == "t2i:a" and not result.files and not wire.requests and "c" in str(result.raw["failures"])


def test_query_when_two_variants_of_one_job_then_save_both(child: Mock) -> None:
    works = [{"url": URL + "?marked", "urlWithoutWatermark": URL}]
    child.return_value = reply({"ok": True, "body": {"generationId": "G", "status": "succeed", "works": works}})
    result = query("kling", "t2i:G,clean:G")
    assert set(result.urls) == {URL, URL + "?marked"} and result.job_id is None


def test_job_ids_when_a_generic_field_lists_ids_then_keep_all(child: Mock) -> None:
    ready = [{"image_id": i, "status": "completed", "image_url": done(str(i))["url"]} for i in (77, 78)]
    child.side_effect = [
        *test_mcp_status.pixverse_preflight(),
        reply({"image_id": [77, 78]}),
        *(reply(row) for row in ready),
    ]
    result = generate("t2i", "cat", backend="pixverse")
    assert result.urls == (done("77")["url"], done("78")["url"]) and result.job_id is None


@pytest.mark.parametrize("group", ["jobs", "results", "data"])
def test_generate_when_only_candidate_is_uploaded_then_track_it(child: Mock, group: str) -> None:
    child.side_effect = [reply({group: [{"id": "J", "status": "uploaded"}]}), reply(done("a"))]
    result = generate("t2i", "cat", backend="higgsfield")
    assert result.urls == (done("a")["url"],) and result.job_id is None
    assert child.call_args.args[0][-1] == "J"


@pytest.mark.parametrize("kind", LAYERS)
@pytest.mark.parametrize("backend", ["pollo", "pollo-cli"])
@pytest.mark.parametrize("count", [1, 3])
def test_wait_when_failed_outputs_have_ids_then_the_job_failed(
    child: Mock, backend: str, kind: str, count: int
) -> None:
    rows = [{"id": f"o{i}", "status": "failed", "failMsg": "no"} for i in range(count)]
    child.return_value = reply(layers(kind, {"credit": 3, "generations": rows}))
    with pytest.raises(BackendError, match="t2i:J: J item 1 failed"):
        collect(backend, ["J"], {}, 60)
    child.assert_called_once()


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("wait", [60, None])
def test_batch_when_an_unnamed_row_failed_then_keep_every_job_that_may_run(
    child: Mock, order: int, wait: float | None
) -> None:
    rows = [RUNNING, {"status": "failed", "reason": "no"}][::order]
    child.return_value = reply({"results": rows, "allTerminal": False})
    result = query("magnific", "t2i:a,b") if wait is None else collect("magnific", ["a", "b"], {}, wait)
    # The rows may have changed places, so either job may be the one that still runs.
    assert pending(result) == ["a", "b"]
    assert "no" in str(result.raw["failures"]) and not result.urls
    child.assert_called_once()


@pytest.mark.parametrize("wait", [True, False])
def test_generate_when_unnamed_submission_rows_failed_and_run_then_warn_about_paid_work(
    child: Mock, wait: bool
) -> None:
    child.return_value = reply({"results": [{"status": "failed", "reason": "no"}, RUNNING]})
    with pytest.raises(BackendError, match="may have been accepted") as error:
        generate("t2i", "cat", backend="higgsfield", wait=wait)
    assert "no" in str(error.value)
    child.assert_called_once()


@pytest.mark.parametrize(
    "field",
    [
        "error_descriptions",
        "error_description",
        "failure_description",
        "failure_descriptions",
        "failure_titles",
        "problem_labels",
        "issue_titles",
        "rejection_descriptions",
        "refusal_topics",
        "deniedNames",
        "warning_titles",
    ],
)
@pytest.mark.parametrize("many", [True, False])
def test_preparation_when_a_described_problem_refuses_then_stop(field: str, many: bool) -> None:
    value = ["Upload failed"] if many else "Upload failed"
    with pytest.raises(BackendError):
        _mcp_results.decode(json.dumps({"media_id": "m", field: value}), "mcx-higgsfield", kind="preparation")


# --- 3. Rows without names ---


@pytest.mark.parametrize("orders", list(itertools.product(["ab", "ba"], repeat=3)))
@pytest.mark.parametrize("generic", [False, True])
def test_wait_when_rows_are_unnamed_then_save_every_job_in_any_order(
    child: Mock, orders: tuple[str, ...], generic: bool
) -> None:
    ready = {"a": 1, "b": 3}
    polls = itertools.count(1)

    def execute(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        poll, asked = next(polls), json.loads(args[args.index("--identifiers") + 1])
        rows = [
            {**(done(job) if poll >= ready[job] else RUNNING), **({"id": f"n-{job}"} if generic else {})}
            for job in orders[min(poll, 3) - 1]
            if job in asked
        ]
        return reply({"results": rows})

    child.side_effect = execute
    result = collect("magnific", ["a", "b"], {}, 60)
    assert sorted(result.urls) == [done("a")["url"], done("b")["url"]] and result.job_id is None


def test_wait_when_guess_by_position_is_later_named_then_trust_the_name(child: Mock) -> None:
    child.side_effect = [
        reply({"results": [done("b"), RUNNING]}),
        reply({"results": [{"identifier": "a", **RUNNING}, done("b", identifier="b")]}),
        reply({"results": [done("a", identifier="a"), done("b", identifier="b")]}),
    ]
    result = collect("magnific", ["a", "b"], {}, 60)
    assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None


@pytest.mark.parametrize("flip", [False, True])
def test_wait_when_one_job_was_finished_by_name_then_never_guess_with_its_row(child: Mock, flip: bool) -> None:
    """Asking for the finished job again would let its row take the place of an open one."""
    ready = {"a": 0, "b": 2, "c": 3}
    polls = itertools.count(1)

    def execute(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        poll, asked = next(polls), json.loads(args[args.index("--identifiers") + 1])
        assert "a" not in asked
        rows = [done(job) if poll >= ready[job] else RUNNING for job in asked]
        return reply({"results": rows[::-1] if flip and poll % 2 else rows})

    child.side_effect = execute
    submitted = {"creations": [done("a", identifier="a"), *({"identifier": job, **RUNNING} for job in "bc")]}
    result = collect("magnific", ["a", "b", "c"], submitted, 60)
    assert sorted(result.urls) == [done(job)["url"] for job in "abc"] and result.job_id is None


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("generic", [False, True])
@pytest.mark.parametrize("named_later", [False, True])
@pytest.mark.parametrize("wait", [60, None])
def test_resume_when_unnamed_rows_move_then_save_each_output_once(
    child: Mock, flip: bool, generic: bool, named_later: bool, wait: float | None
) -> None:
    def row(job: str, sig: int) -> dict:
        return {**done(job), "url": f"{done(job)['url']}?v={job}&sig={sig}", **({"id": f"n-{job}"} if generic else {})}

    child.return_value = reply({"results": [row("b", 1), RUNNING]})
    first = query("magnific", "t2i:a,b") if wait is None else collect("magnific", ["a", "b"], {}, wait)
    assert pending(first) == ["a", "b"] and first.job_id and "#saved=" in first.job_id and len(first.files) == 1
    child.return_value = reply({"results": [row("b", 2), RUNNING]})
    again = query("magnific", first.job_id)
    assert pending(again) == ["a", "b"] and not again.files
    rows = [{**row(job, 3), **({"identifier": job} if named_later else {})} for job in ("ab" if flip else "ba")]
    child.return_value = reply({"results": rows})
    last = query("magnific", again.job_id or "")
    assert last.urls == (row("a", 3)["url"],) and last.job_id is None


def test_query_when_rows_are_named_then_token_stays_narrow(child: Mock) -> None:
    child.return_value = reply({"results": [done("a", identifier="a"), {"identifier": "b", **RUNNING}]})
    assert query("magnific", "t2i:a,b").job_id == "t2i:b"


# --- 4, 9 and 10. Terminal flags and repeated layers ---


@pytest.mark.parametrize("kind", LAYERS)
@pytest.mark.parametrize("flag", [{}, {"allTerminal": False}, {"allTerminal": True}])
def test_batch_when_reply_comes_in_layers_then_only_unanswered_jobs_stay_open(
    child: Mock, kind: str, flag: dict
) -> None:
    first = reply(layers(kind, {"results": [done("a", identifier="a")], **flag}))
    child.return_value = first
    assert query("magnific", "t2i:a,b").job_id == "t2i:b"
    child.return_value = None
    child.side_effect = [first, reply(layers(kind, {"results": [done("b", identifier="b")]}))]
    result = collect("magnific", ["a", "b"], {}, 60)
    assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None


def test_wait_when_all_is_terminal_but_unmatched_then_stop(child: Mock) -> None:
    child.return_value = reply({"results": [done("x"), done("y"), done("z")], "allTerminal": True})
    result = collect("magnific", ["a", "b"], {}, 90)
    assert len(result.files) == 3 and pending(result) == ["a", "b"]
    child.assert_called_once()


@pytest.mark.parametrize("kind", LAYERS)
@pytest.mark.parametrize("wait", [True, False])
def test_generate_when_submission_is_mixed_then_only_open_jobs_are_pending(child: Mock, kind: str, wait: bool) -> None:
    rows = [done("a", identifier="a"), {"identifier": "b", **RUNNING}]
    child.side_effect = [reply(layers(kind, {"creations": rows})), reply({"results": [done("b", identifier="b")]})]
    result = generate("t2i", "cat", backend="magnific", wait=wait)
    if wait:
        assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None
    else:
        assert result.urls == (done("a")["url"],) and result.job_id == "t2i:b"


# --- 6. Failed side results ---


@pytest.mark.parametrize("field", ["video_url", "videoUrl", "videos", "video", "files", "media", "url", "output_url"])
@pytest.mark.parametrize("side", ["result", "output"])
def test_query_when_only_the_thumbnail_failed_then_save_the_video(child: Mock, field: str, side: str) -> None:
    value = [{"url": URL}] if field in ("videos", "files", "media") else URL
    child.return_value = reply({"job_id": "J", "status": "completed", field: value, side: THUMBNAIL})
    assert query("higgsfield", "t2v:J").urls == (URL,)


def test_query_when_resumed_output_shares_the_job_id_then_save_the_new_one(child: Mock) -> None:
    child.return_value = reply({"generations": [done("x", id="J"), {"id": "J", **RUNNING}]})
    first = query("pollo", "t2i:J")
    assert first.urls == (done("x")["url"],) and first.job_id
    child.return_value = reply(
        {"generations": [{**done("x", id="J"), "url": done("x")["url"] + "?s"}, done("y", id="J")]}
    )
    assert query("pollo", first.job_id).urls == (done("y")["url"],)


# --- 1, 7 and 13. Preparation ---


def prepare(extra: dict) -> dict:
    return _mcp_results.decode(json.dumps({"media_id": "m", **extra}), "mcx-higgsfield", kind="preparation")


REFUSED_LISTS = ["failures", "notes", "log", "logs", "issues", "problems", "result", "output", "info", "notices", "x"]


@pytest.mark.parametrize("field", REFUSED_LISTS)
@pytest.mark.parametrize("words", ["Upload failed", "Upload rejected: file too large", "Not signed in"])
def test_preparation_when_any_plain_list_refuses_then_never_pay(child: Mock, field: str, words: str) -> None:
    child.side_effect = [reply({"media_id": "stale", field: ["ok", words]}), reply({"job_id": "paid"})]
    with pytest.raises(BackendError):
        generate("i2i", "cat", backend="higgsfield", images=[URL], wait=False)
    child.assert_called_once()


@pytest.mark.parametrize(
    "words",
    [
        "PUT https://m.test/u?x=1,failed",
        "Uploaded https://m.test/a.png,failed",
        "PUT https://m.test/a.png)failed: 403",
        "https://m.test/a.png:failed",
        "https://m.test/a.png-failed",
        "Upload failed(cat.png)",
        "Upload failed/cat.png",
        "Upload 'failed'cat.png",
        "access denied->cat.png",
        "cat.png failed",
        "no_error but upload_failed",
        "not rejected, insufficient credits",
    ],
)
def test_preparation_when_refusal_touches_a_name_then_stop(words: str) -> None:
    with pytest.raises(BackendError):
        prepare({"message": words})


@pytest.mark.parametrize(
    "extra",
    [
        {"status": "no_error"},
        {"result": "no-error"},
        {"message": "No errors."},
        {"content_policy": "not_rejected"},
        {"bucket": "error-logs"},
        {"message": "Saved (my_error.png) at <https://m.test/failed/a.png>."},
        {"headers": {"x-amz-meta-origin": "error.png"}},
        {"files": ["my_error.png"]},
        {"urls": ["https://m.test/upload-failed/1"]},
        {"hashtags": ["failed", "error"]},
        {"negativePrompts": ["failed render"]},
    ],
)
def test_preparation_when_nothing_was_refused_then_accept(extra: dict) -> None:
    assert prepare(extra)["media_id"] == "m"


# --- 14. Credentials ---


@pytest.mark.parametrize(
    "value",
    [
        "Signed in as me@x.test",
        "GET /a?access_token=LEAKME&b=1 failed",
        "Authorization: Bearer LEAKME",
        "Invalid API key: LEAKME",
        "url=https://m.test/a,access_token=LEAKME",
        {"email": ["me@x.test"]},
        {"emails": ["me@x.test", "b@x.test"]},
        {"email": {"address": "me@x.test"}},
        {"access_token": ["LEAKME"]},
        {"userToken": "LEAKME"},
        {"access_token": {"value": "LEAKME"}},
        {"access_token": {"a": 'x"}LEAKME', "b": [{"c": "LEAKME\\\\"}]}},
        {"cookies": [{"name": "s", "value": "LEAKME"}, 7]},
        {"access_token": [["LEAKME"], "it's LEAKME"]},
        'access_token={"value": "LEAKME"}',
        '{"access_token": {"value": "LEAKME',
    ],
)
def test_text_when_it_shows_account_data_then_hide_it(value: object) -> None:
    text = value if isinstance(value, str) else json.dumps(value)
    for shown in (redact_reply(text), str(BackendError(text)), str(compact({"note": value}))):
        assert "LEAKME" not in shown and "x.test" not in shown


@pytest.mark.parametrize("depth", range(4))
def test_nested_json_when_secret_contains_a_quote_then_hide_all_of_it(depth: int) -> None:
    value: dict = {"password": 'ab"LEAKME', "nextPageToken": "page2"}
    for _ in range(depth):
        value = {"x": json.dumps(value)}
    shown = redact_reply(json.dumps(value))
    assert "LEAKME" not in shown and "page2" in shown


@pytest.mark.parametrize(
    "text",
    [
        "next_page_token=page2",
        "Resume token: t2i:J7",
        "Unsaved: https://m.test/a.png?token=abc&sig=1",
        "Job t2i:J?runner_id=r&provider=flow",
        "PixVerse idempotency_key: abc-1",
        "icon@2x.png",
        '{"nextPageToken": "page2"}',
    ],
)
def test_text_when_the_user_needs_it_then_keep_it(text: str) -> None:
    assert redact_reply(text) == text and redact(text) == text


@pytest.mark.parametrize("depth", range(4))
@pytest.mark.parametrize("show", [json.dumps, repr])
def test_nested_json_when_private_key_holds_an_object_then_hide_only_that(depth: int, show: Callable) -> None:
    value: dict = {"access_token": {"v": "a}LEAKME'", "w": [{"x": "LEAKME"}]}, "nextPageToken": "page2"}
    for _ in range(depth):
        value = {"x": json.dumps(value), "after": "kept"}
    shown = redact_reply(show(value))
    assert "LEAKME" not in shown and "page2" in shown and shown.count("kept") == depth


@pytest.mark.parametrize(
    "text",
    [
        '"token":{' * 200_000,
        '"token":{}' * 200_000,
        "A" * 3_000_000,
        "\\" * 300_000,
        "a-" * 1_000_000,
        "x.y@" * 300_000,
        '"token' * 200_000,
    ],
)
def test_large_replies_are_redacted_in_linear_time(text: str) -> None:
    start = time.process_time()
    redact_reply(text)
    assert time.process_time() - start < 5


def test_query_when_failure_text_shows_account_data_then_hide_it(child: Mock) -> None:
    failed = {"status": "failed", "error": "me@x.test: access_token=LEAKME expired"}
    child.return_value = reply({"generations": [done("a"), failed]})
    result = query("pollo", "t2i:J")
    assert result.files and "expired" in str(result.raw["failures"])
    assert "x.test" not in str(result.raw) and "LEAKME" not in str(result.raw)
