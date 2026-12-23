# this_file: tests/test_mcp_edge_cases.py
"""Rare account replies: unknown handles, near-identical links, input images and credentials in error text."""

import json
import time
from unittest.mock import Mock

import pytest

from tests import test_mcp_status
from tests.conftest import Wire
from tests.test_mcp_matching import INPUT, RUNNING, done, pending
from tests.test_mcp_status import URL, reply
from twat_genai import BackendError, generate, query
from twat_genai.backends._secrets import compact, redact_reply

child = test_mcp_status.child
HANDLES = ["generation_id", "generationId", "task_id", "job_id", "video_id", "identifier"]
VIDEO = "https://media.test/clip.mp4"


# --- A. A finished parent with its own ID ---


@pytest.mark.parametrize("handle", HANDLES)
@pytest.mark.parametrize("group", ["results", "generations"])
@pytest.mark.parametrize("wait", [True, False])
@pytest.mark.parametrize("backend", ["higgsfield", "magnific"])
def test_generate_when_finished_parent_has_an_id_then_any_child_handle_is_an_output(
    child: Mock, backend: str, handle: str, group: str, wait: bool
) -> None:
    outputs = [{handle: f"o{i}", "url": done(f"o{i}")["url"]} for i in range(2)]
    child.return_value = reply({"id": "J", "status": "completed", group: outputs})
    result = generate("t2i", "cat", backend=backend, wait=wait)
    assert result.urls == tuple(o["url"] for o in outputs) and result.job_id is None and "failures" not in result.raw
    child.assert_called_once()


def test_generate_when_parent_is_not_finished_then_children_with_handles_are_jobs(child: Mock) -> None:
    child.return_value = reply({"id": "request", "results": [{"job_id": "a", "url": URL}, {"job_id": "b", **RUNNING}]})
    result = generate("t2i", "cat", backend="higgsfield", wait=False)
    assert "b" in pending(result) and "request" not in pending(result)


# --- B. Links that differ only in a token ---


@pytest.mark.parametrize("shared_id", [True, False])
def test_resume_when_links_differ_only_in_token_then_save_the_second(child: Mock, shared_id: bool) -> None:
    first, second = (
        {**done("x"), "url": f"{URL}?token={token}", **({"id": "J"} if shared_id else {})} for token in ("AAA", "BBB")
    )
    child.side_effect = [reply({"generations": [first, RUNNING]}), reply({"generations": [first, second]})]
    begun = query("pollo", "t2i:J")
    assert begun.urls == (first["url"],) and begun.job_id
    ended = query("pollo", begun.job_id)
    assert ended.urls == (second["url"],) and ended.job_id is None


def test_resume_when_unnamed_links_differ_only_in_token_then_save_the_second(child: Mock) -> None:
    first, second = ({**done("x"), "url": f"{URL}?token={token}"} for token in ("AAA", "BBB"))
    child.side_effect = [reply({"results": [first, RUNNING]}), reply({"results": [first, second]})]
    begun = query("magnific", "t2i:a,b")
    ended = query("magnific", begun.job_id or "")
    assert ended.urls == (second["url"],) and ended.job_id is None


def test_resume_when_two_outputs_look_the_same_then_the_full_link_tells_them_apart(child: Mock) -> None:
    """Signing fields may be all that differs. Then neither output may hide the other."""
    one, two = ({**done("x"), "url": f"{URL}?sig={sig}"} for sig in "12")
    child.side_effect = [
        reply({"results": [one, two, RUNNING]}),
        reply({"results": [one, two, {**done("x"), "url": f"{URL}?sig=3"}]}),
    ]
    begun = query("magnific", "t2i:a,b,c")
    assert set(begun.urls) == {one["url"], two["url"]}
    assert query("magnific", begun.job_id or "").urls == (f"{URL}?sig=3",)


# --- C. One job was asked for ---


@pytest.mark.parametrize("backend", ["higgsfield", "magnific", "pika", "runway"])
@pytest.mark.parametrize("handle", ["generation_id", "generationId", "video_id", "identifier"])
def test_query_when_only_outputs_have_unknown_handles_then_save_them(child: Mock, backend: str, handle: str) -> None:
    child.return_value = reply({"status": "completed", "images": [{handle: "x", "url": URL}]})
    result = query(backend, "t2i:J")
    assert result.urls == (URL,) and result.job_id is None and "failures" not in result.raw


@pytest.mark.parametrize("handle", ["task_id", "job_id"])
def test_query_when_batch_envelope_has_a_request_handle_then_its_unnamed_row_is_ours(child: Mock, handle: str) -> None:
    child.return_value = reply({handle: "wait-1", "results": [done("a")]})
    result = query("magnific", "t2i:a")
    assert result.urls == (done("a")["url"],) and result.job_id is None


@pytest.mark.parametrize(
    ("backend", "body"),
    [
        ("magnific", {"task_id": "wait-1", "results": [done("c", identifier="c")]}),
        ("magnific", {"task_id": "wait-1", "results": [done("x"), done("c", identifier="c")]}),
        ("magnific", {"identifier": "c", "results": [done("x")]}),
        ("magnific", {"task_id": "c", "status": "completed", "results": [done("x")]}),
        ("higgsfield", {"task_id": "c", "results": [done("x")]}),
        ("higgsfield", {"status": "completed", "result": done("c", job_id="c")}),
        ("higgsfield", {"status": "completed", "images": [done("c", identifier="c")]}),
    ],
)
def test_query_when_a_row_with_a_status_names_another_job_then_refuse_it(
    child: Mock, backend: str, body: dict, wire: Wire
) -> None:
    child.return_value = reply(body)
    result = query(backend, "t2i:a")
    assert result.job_id == "t2i:a" and not result.files and not wire.requests


# --- D. The input image of a video job ---


@pytest.mark.parametrize("backend", ["higgsfield", "heygen", "magnific", "pika", "pixverse"])
@pytest.mark.parametrize("extra", [{"video": {"status": "failed"}}, {"videos": [{"status": "failed"}]}, {}])
@pytest.mark.parametrize("field", ["image_url", "imageUrl", "image", "images"])
def test_query_when_video_job_only_shows_an_image_then_never_save_it(
    child: Mock, backend: str, extra: dict, field: str, wire: Wire
) -> None:
    child.return_value = reply(
        {"job_id": "J", "status": "completed", field: [{"url": INPUT}] if field == "images" else INPUT, **extra}
    )
    with pytest.raises(BackendError, match="J"):
        query(backend, "i2v:J")
    assert not wire.requests


@pytest.mark.parametrize("field", ["video", "video_url", "videos"])
def test_query_when_video_job_shows_image_and_video_then_save_the_video(child: Mock, field: str) -> None:
    value = [{"url": VIDEO, "image_url": INPUT}] if field == "videos" else VIDEO
    child.return_value = reply({"job_id": "J", "status": "completed", "image_url": INPUT, "image": INPUT, field: value})
    result = query("higgsfield", "i2v:J")
    assert result.urls == (VIDEO,) and result.job_id is None


@pytest.mark.parametrize(
    ("link", "saved"),
    [
        (VIDEO + "?sig=1", True),
        ("https://media.test/dl?file=clip.mp4&sig=1", True),
        ("https://media.test/poster.jpg?for=clip.mp4", False),
        ("https://media.test/dl?file=poster.jpg", False),
    ],
)
def test_query_when_video_is_listed_as_an_image_then_its_link_decides(child: Mock, link: str, saved: bool) -> None:
    child.return_value = reply({"job_id": "J", "status": "completed", "images": [{"url": link}]})
    if saved:
        assert query("heygen", "t2v:J").urls == (link,)
    else:
        with pytest.raises(BackendError, match="No media"):
            query("heygen", "t2v:J")


def test_query_when_image_job_failed_beside_its_video_field_then_input_is_not_saved(child: Mock, wire: Wire) -> None:
    child.return_value = reply(
        {"job_id": "J", "status": "completed", "image_url": INPUT, "video": {"status": "failed"}}
    )
    with pytest.raises(BackendError, match="failed"):
        query("higgsfield", "i2i:J")
    assert not wire.requests


def test_generate_when_video_submission_only_shows_the_input_then_poll(child: Mock) -> None:
    child.side_effect = [
        reply({"job_id": "J", "status": "completed", "image_url": INPUT}),
        reply({"job_id": "J", "status": "completed", "video_url": VIDEO}),
    ]
    result = generate("t2v", "waves", backend="heygen")
    assert result.urls == (VIDEO,) and result.job_id is None


# --- E. A requested job inside another job's reply ---


@pytest.mark.parametrize("backend", ["higgsfield", "magnific"])
@pytest.mark.parametrize("status", [True, False])
def test_query_when_a_nested_row_names_another_requested_job_then_it_answers_that_job(
    child: Mock, backend: str, status: bool
) -> None:
    handle = "identifier" if backend == "magnific" else "job_id"
    row = {**done("b"), handle: "b"} if status else {handle: "b", "url": done("b")["url"]}
    first = {handle: "a", "status": "completed", "results": [{"url": done("a")["url"]}, row]}
    if status:
        first["results"][0]["status"] = "completed"
    child.side_effect = [reply(first), reply({handle: "b", **RUNNING})]
    result = query(backend, "t2i:a,b")
    assert set(result.urls) == {done("a")["url"], done("b")["url"]} and result.job_id is None


@pytest.mark.parametrize("status", [True, False])
def test_query_when_the_only_nested_row_is_another_jobs_then_the_parent_stays_open(child: Mock, status: bool) -> None:
    row = {"identifier": "b", "url": done("b")["url"], **({"status": "completed"} if status else {})}
    child.return_value = reply({"identifier": "a", "status": "completed", "results": [row]})
    result = query("magnific", "t2i:a,b")
    assert result.urls == (done("b")["url"],) and pending(result) == ["a"]


def test_query_when_a_nested_row_of_another_requested_job_failed_then_only_that_job_failed(child: Mock) -> None:
    rows = [done("a"), {"identifier": "b", "status": "failed", "reason": "policy"}]
    child.return_value = reply({"identifier": "a", "status": "completed", "results": rows})
    result = query("magnific", "t2i:a,b")
    assert result.urls == (done("a")["url"],) and result.job_id is None and "policy" in str(result.raw["failures"])


# --- F. Credentials in error text ---


@pytest.mark.parametrize(
    "text",
    [
        'api_key="LEAK"',
        "api_key='LEAK LEAK'",
        'secret_key = "LEAK',
        "run --api-key LEAK now",
        "run --api-key=LEAK",
        'run --access-token "LEAK"',
        "run --token LEAK",
        "['x', '--api-key', 'LEAK']",
        "token=LEAK",
        'bad token = "LEAK"',
        "/a?token=LEAK&b=1",
        "Cookie: sid=LEAK",
        "Set-Cookie: sid=LEAK; other=LEAK; Path=/",
        'Cookie: sid="LEAK"; b=LEAK',
        '{"credentials":{"key":"LEAK"}}',
        '{"credentials":"LEAK"}',
        '{"secretKeys":["LEAK"]}',
        '{"secretAccessKey":"LEAK"}',
        'credentials={"key":"LEAK"}',
    ],
)
def test_error_text_when_it_holds_a_credential_then_hide_it(text: str) -> None:
    for shown in (redact_reply(text), redact_reply(json.dumps({"error": text, "after": "kept"}))):
        assert "LEAK" not in shown
    assert "kept" in shown or text.count('"') % 2  # A value without an end hides the rest.
    assert "LEAK" not in str(compact({"note": text}))


@pytest.mark.parametrize("value", [{"credentials": {"key": "LEAK"}}, {"secretKeys": ["LEAK"]}, {"secret_key": "LEAK"}])
def test_data_when_a_field_holds_credentials_then_hide_it(value: dict) -> None:
    assert "LEAK" not in str(compact(value))


@pytest.mark.parametrize(
    "text",
    [
        "resume_token=t2i:J7",
        "Resume token=t2i:J7",
        "page_token=page2",
        "nextPageToken=page2",
        "next page token = page2",
        "--page-token page2",
        "--resume-token t2i:J7",
        "Resume token: t2i:J7",
        "Invalid credentials: sign in again",
        "https://media.test/a.png?token=abc",
        '{"error": "missing token=", "nextPageToken": "page2"}',
        "max_tokens=100",
    ],
)
def test_error_text_when_the_user_needs_it_then_keep_it(text: str) -> None:
    assert redact_reply(text) == text


@pytest.mark.parametrize("text", ["--" * 1_000_000, "Cookie: " * 300_000, 'token="' * 300_000, "secret" * 400_000])
def test_large_error_text_when_redacted_then_time_is_linear(text: str) -> None:
    start = time.process_time()
    redact_reply(text)
    assert time.process_time() - start < 5
