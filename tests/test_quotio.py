# this_file: tests/test_quotio.py
"""The three Quotio backends against their OpenAI-compatible proxy."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import cast

import httpx
import pytest

from tests.conftest import PNG
from twat_genai.backends.base import BackendError, MediaRequest, Operation
from twat_genai.backends.quotio_gpt import QuotioGPTBackend
from twat_genai.backends.quotio_grok import QuotioGrokBackend
from twat_genai.backends.quotio_nano import QuotioNanoBackend

B64 = base64.b64encode(PNG).decode()
MP4 = b"\0\0\0\x18ftypisom" + b"frames"


def request(
    operation: str,
    *,
    images: tuple[str, ...] = (),
    model: str | None = None,
    dry_run: bool = False,
    output: Path | None = None,
    **params: object,
) -> MediaRequest:
    """Build a small request for direct backend tests."""
    return MediaRequest(cast("Operation", operation), "make it", images, model, output, dry_run=dry_run, params=params)


def body(sent: httpx.Request) -> dict:
    """Decode one JSON request body."""
    return json.loads(sent.content)


@pytest.mark.parametrize(
    ("backend", "model", "path"),
    [
        (QuotioGPTBackend(), "gpt-image-2", "/images/generations"),
        (QuotioNanoBackend(), "gemini-3.1-flash-image", "/chat/completions"),
        (QuotioGrokBackend(), "grok-imagine-image", "/images/generations"),
    ],
)
def test_quotio_t2i_when_called_then_payload_and_image_are_returned(wire, monkeypatch, backend, model, path):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    if backend.name == "quotio-nano":
        response = {"choices": [{"message": {"images": [{"image_url": {"url": f"data:image/png;base64,{B64}"}}]}}]}
    else:
        response = {"data": [{"b64_json": B64}]}
    wire.handler = lambda sent: httpx.Response(200, json=response)

    result = backend.generate(request("t2i", size="1024x768", quality="high"))

    sent = wire.requests[0]
    assert sent.url == f"http://127.0.0.1:8317/v1{path}"
    assert sent.headers["authorization"] == "Bearer q-key"
    payload = body(sent)
    assert payload["model"] == model
    assert payload["size"] == "1024x768"
    assert payload["quality"] == "high"
    assert payload.get("n") == (None if backend.name == "quotio-nano" else 1)
    assert result.files[0].read_bytes() == PNG


@pytest.mark.parametrize("backend", [QuotioGPTBackend(), QuotioGrokBackend()])
def test_quotio_openai_image_i2i_when_mask_given_then_multipart_edit_is_sent(
    wire, monkeypatch, backend, png_file, tmp_path
):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    mask = tmp_path / "mask.png"
    mask.write_bytes(PNG)
    wire.handler = lambda sent: httpx.Response(200, json={"data": [{"b64_json": B64}]})

    result = backend.generate(request("i2i", images=(png_file,), mask=str(mask), n=2))

    sent = wire.requests[0]
    assert sent.url.path == "/v1/images/edits"
    assert sent.headers["authorization"] == "Bearer q-key"
    multipart = sent.content
    assert all(value in multipart for value in (b'name="image"', b'name="mask"', PNG, b'name="n"', b"2"))
    assert len(result.files) == 1


def test_quotio_nano_i2i_when_called_then_chat_message_contains_data_uri(wire, monkeypatch, png_file):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda sent: httpx.Response(
        200, json={"choices": [{"message": {"images": [{"image_url": {"url": f"data:image/png;base64,{B64}"}}]}}]}
    )

    QuotioNanoBackend().generate(request("i2i", images=(png_file,), output_format="png"))

    payload = body(wire.requests[0])
    content = payload["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "make it"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == f"data:image/png;base64,{B64}"
    assert payload["output_format"] == "png"


@pytest.mark.parametrize("raw", [{}, {"choices": []}, {"choices": [None]}, {"choices": [{"message": None}]}])
def test_quotio_nano_when_response_is_malformed_then_backend_error(raw):
    with pytest.raises(BackendError, match="returned no image"):
        QuotioNanoBackend.response_images(raw)


@pytest.mark.parametrize("backend", [QuotioGPTBackend(), QuotioNanoBackend(), QuotioGrokBackend()])
def test_quotio_image_when_dim_given_then_sent_as_normalized_size(backend):
    payload = backend.payload(request("t2i", dim="16:9"))
    assert payload["size"] == "1024x576"


@pytest.mark.parametrize(("operation", "with_image"), [("t2v", False), ("i2v", True)])
def test_quotio_grok_video_when_done_then_payload_polled_and_video_saved(
    wire, monkeypatch, png_file, operation, with_image
):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")

    def handler(sent):
        if sent.method == "POST":
            return httpx.Response(200, json={"request_id": "job-7"})
        if sent.url.host == "127.0.0.1":
            return httpx.Response(200, json={"status": "done", "video": {"url": "https://cdn.test/video.mp4"}})
        assert "authorization" not in sent.headers
        return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})

    wire.handler = handler
    images = (png_file,) if with_image else ()
    result = QuotioGrokBackend().generate(
        request(operation, images=images, model="grok-imagine-video", size="1920x1080", duration=6)
    )

    payload = body(wire.sent("POST")[0])
    assert payload == {
        "model": "grok-imagine-video",
        "prompt": "make it",
        "aspect_ratio": "16:9",
        "duration": 6,
        **({"image": {"url": f"data:image/png;base64,{B64}"}} if with_image else {}),
    }
    assert wire.sent("GET")[0].url.path == "/v1/videos/job-7"
    assert result.files[0].read_bytes() == MP4
    assert result.urls == ("https://cdn.test/video.mp4",)


def test_quotio_grok_video_when_poll_times_out_then_job_id_returned_without_resubmission(wire, monkeypatch):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda sent: httpx.Response(
        200, json={"request_id": "job-8"} if sent.method == "POST" else {"status": "processing"}
    )

    result = QuotioGrokBackend().generate(request("t2v", model="grok-imagine-video", timeout=0))

    assert result.job_id == "t2v:job-8"
    assert result.files == ()
    assert len(wire.sent("POST")) == 1


def test_quotio_grok_video_when_dim_given_then_sent_as_aspect_ratio():
    result = QuotioGrokBackend().generate(request("t2v", model="grok-imagine-video", dim="16:9", dry_run=True))
    assert result.raw["payload"]["aspect_ratio"] == "16:9"
    assert result.raw["payload"]["model"] == "grok-imagine-video"
    assert "dim" not in result.raw["payload"]


def test_quotio_grok_video_when_submission_has_no_request_id_then_uncertain_error(wire, monkeypatch):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda sent: httpx.Response(200, json={})
    with pytest.raises(BackendError, match=r"(?s)unsafe request_id.*may have been accepted"):
        QuotioGrokBackend().generate(request("t2v", model="grok-imagine-video"))
    assert len(wire.sent("POST")) == 1


def test_quotio_grok_query_when_done_then_does_not_submit(wire, monkeypatch, tmp_path):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")

    def handler(sent):
        if sent.url.host == "127.0.0.1":
            return httpx.Response(200, json={"status": "done", "video": {"url": "https://cdn.test/video.mp4"}})
        return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})

    wire.handler = handler
    result = QuotioGrokBackend().query("t2v:job-9", output=tmp_path / "out.mp4")

    assert wire.sent("POST") == []
    assert result.files == (tmp_path / "out.mp4",)


@pytest.mark.parametrize("job_id", ["t2v:../secret", "t2v:id?key=value", "t2v:id/child", "bad:id"])
def test_quotio_grok_query_when_job_id_is_unsafe_then_no_request(wire, job_id):
    with pytest.raises(BackendError, match="Invalid Quotio Grok job ID"):
        QuotioGrokBackend().query(job_id)
    assert wire.requests == []


def test_quotio_grok_when_poll_fails_then_error_retains_resumable_job_id(wire, monkeypatch):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda sent: httpx.Response(
        200,
        json={"request_id": "job-10"} if sent.method == "POST" else {"status": "failed", "error": "moderation"},
    )
    with pytest.raises(BackendError, match=r"t2v:job-10.*moderation"):
        QuotioGrokBackend().generate(request("t2v", model="grok-imagine-video"))
    assert len(wire.sent("POST")) == 1


@pytest.mark.parametrize("backend", [QuotioGPTBackend(), QuotioNanoBackend(), QuotioGrokBackend()])
def test_quotio_when_key_missing_then_named_before_request(wire, monkeypatch, backend):
    monkeypatch.delenv("QUOTIO_API_KEY", raising=False)
    with pytest.raises(BackendError, match=r"No API key\. Set QUOTIO_API_KEY"):
        backend.generate(request("t2i"))
    assert wire.requests == []


@pytest.mark.parametrize("backend", [QuotioGPTBackend(), QuotioNanoBackend(), QuotioGrokBackend()])
def test_quotio_when_http_error_then_backend_error_and_key_redacted(wire, monkeypatch, backend):
    monkeypatch.setenv("QUOTIO_API_KEY", "QUOTIOSECRET")
    wire.handler = lambda sent: httpx.Response(401, text=f"bad {sent.headers['authorization']}")
    with pytest.raises(BackendError, match=r"HTTP 401: bad Bearer \*\*\*") as caught:
        backend.generate(request("t2i"))
    assert "QUOTIOSECRET" not in str(caught.value)
    assert len(wire.requests) == 1


@pytest.mark.parametrize("backend", [QuotioGPTBackend(), QuotioNanoBackend(), QuotioGrokBackend()])
def test_quotio_when_dry_run_then_no_key_or_request(wire, monkeypatch, backend):
    monkeypatch.delenv("QUOTIO_API_KEY", raising=False)
    result = backend.generate(request("t2i", dry_run=True))
    assert result.raw["dry_run"] is True
    assert result.raw["url"].startswith("http://127.0.0.1:8317/v1/")
    assert wire.requests == []


@pytest.mark.parametrize("backend", [QuotioGPTBackend(), QuotioNanoBackend(), QuotioGrokBackend()])
def test_quotio_i2i_dry_run_when_image_is_remote_then_no_read(wire, monkeypatch, backend):
    monkeypatch.delenv("QUOTIO_API_KEY", raising=False)
    result = backend.generate(request("i2i", images=("https://input.test/image.png",), dry_run=True))
    assert result.raw["dry_run"] is True
    assert wire.requests == []


def test_quotio_when_base_url_set_then_used_without_key_in_url(monkeypatch):
    monkeypatch.setenv("TWAT_QUOTIO_BASE_URL", "https://proxy.test/api/")
    result = QuotioGPTBackend().generate(request("t2i", dry_run=True))
    assert result.raw["url"] == "https://proxy.test/api/images/generations"
    assert "key" not in result.raw["url"]


def test_grok_when_image_option_given_for_video_then_no_submission(wire, monkeypatch):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    with pytest.raises(BackendError, match="quality"):
        QuotioGrokBackend().generate(request("t2v", quality="high"))
    assert not wire.requests


def test_grok_when_status_read_recovers_then_resets_retry_budget(wire, monkeypatch):
    from twat_genai.backends import _http

    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    pauses = []
    monkeypatch.setattr(_http, "sleep", pauses.append)
    monkeypatch.setattr(_http.time, "monotonic", lambda: sum(pauses))
    replies = iter(
        [
            httpx.Response(200, json={"request_id": "job"}),
            *[httpx.Response(404) for _ in range(4)],
            httpx.Response(200, json={"status": "processing"}),
            httpx.Response(200, text="gateway"),
            httpx.Response(503),
            httpx.Response(404),
            httpx.Response(404),
            httpx.Response(200, json={"status": "done", "video": {"url": "https://cdn.test/a.mp4"}}),
            httpx.Response(404),
            httpx.Response(200, content=MP4),
        ]
    )
    wire.handler = lambda req: next(replies)
    result = QuotioGrokBackend().generate(request("t2v"))
    assert result.files[0].read_bytes() == MP4 and len(wire.sent("POST")) == 1
    assert pauses == [2.5, 2, 4, 8, 10] * 2 + [2]


def test_grok_when_status_stays_missing_then_returns_id(wire, monkeypatch, warnings):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda req: (
        httpx.Response(200, json={"request_id": "job"}) if req.method == "POST" else httpx.Response(404)
    )
    result = QuotioGrokBackend().generate(request("t2v"))
    assert result.job_id == "t2v:job" and "404" in "".join(warnings)
    assert len(wire.sent("POST")) == 1 and len(wire.sent("GET")) == 5


@pytest.mark.parametrize("state", ["expired", "cancelled", "canceled", "rejected", "error", "aborted", "timed_out"])
def test_grok_query_when_final_failure_then_identifies_state(wire, monkeypatch, state):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda req: httpx.Response(200, json={"status": state, "message": "reason"})
    with pytest.raises(BackendError, match=f"job-9.*{state}.*reason"):
        QuotioGrokBackend().query("t2v:job-9")
    assert len(wire.requests) == 1


@pytest.mark.parametrize("submit", [False, True])
def test_grok_when_unknown_status_then_returns_latest_state(wire, monkeypatch, submit):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda req: httpx.Response(
        200, json={"request_id": "job"} if req.method == "POST" else {"status": "on_hold"}
    )
    backend = QuotioGrokBackend()
    result = backend.generate(request("t2v", timeout=0)) if submit else backend.query("t2v:job")
    assert result.job_id == "t2v:job" and result.raw["status"] == "on_hold"


def test_grok_query_when_different_jobs_then_distinct_default_files(wire, monkeypatch):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda req: (
        httpx.Response(200, content=MP4)
        if req.url.host == "cdn.test"
        else httpx.Response(200, json={"status": "done", "video": {"url": "https://cdn.test/a.mp4"}})
    )
    jobs = ("abc", "xyz", "a_b", "a-b", "a" * 70 + "1", "a" * 70 + "2")
    files = [QuotioGrokBackend().query(f"t2v:{job}", overwrite=True).files[0] for job in jobs]
    assert "abc" in files[0].name and "xyz" in files[1].name
    assert len(set(files)) == len(jobs)


def test_grok_when_submission_already_rejected_then_no_poll(wire, monkeypatch):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    wire.handler = lambda req: httpx.Response(
        200, json={"request_id": "job", "status": "rejected", "message": "moderation"}
    )
    with pytest.raises(BackendError, match=r"job.*rejected.*moderation"):
        QuotioGrokBackend().generate(request("t2v"))
    assert len(wire.requests) == 1
