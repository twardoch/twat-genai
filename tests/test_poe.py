# this_file: tests/test_poe.py
"""Poe image-to-video requests and responses."""

from __future__ import annotations

import json

import httpx
import pytest

from twat_genai import BackendError, generate

MP4 = b"\0\0\0\x18ftypisom" + b"frames"


def body(request: httpx.Request) -> dict:
    """Decode one recorded JSON request."""
    return json.loads(request.content)


def chat(text: str) -> httpx.Response:
    """Build a Poe-compatible chat completion."""
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def test_poe_when_i2v_then_payload_link_and_video_saved(wire, monkeypatch, png_file, tmp_path):
    monkeypatch.setenv("POE_API_KEY", "poe-key")

    def handler(request):
        if request.method == "POST":
            return chat("Your clip: https://cdn.test/generated.mp4")
        assert "authorization" not in request.headers
        return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})

    wire.handler = handler
    result = generate("i2v", "pan slowly", backend="poe", images=png_file)

    sent = wire.requests[0]
    assert str(sent.url) == "https://api.poe.com/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer poe-key"
    payload = body(sent)
    assert payload["model"] == "Wan-2.6-N"
    assert payload["stream"] is False
    content = payload["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "pan slowly"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert result.urls == ("https://cdn.test/generated.mp4",)
    assert result.files == (tmp_path / "pan-slowly.mp4",)
    assert result.files[0].read_bytes() == MP4


def test_poe_when_enhance_then_motion_prompt_is_used(wire, monkeypatch, png_file):
    monkeypatch.setenv("POE_API_KEY", "poe-key")

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})
        if body(request)["model"] == "DeepSeek-V4.1-FlashT":
            return chat("Thinking...\n> internal notes\n\nA concise enhanced scene")
        return chat("https://cdn.test/enhanced.webm")

    wire.handler = handler
    generate("i2v", "initial motion", backend="poe", images=png_file, enhance=True)
    assert [body(request)["model"] for request in wire.sent("POST")] == ["DeepSeek-V4.1-FlashT", "Wan-2.6-N"]
    assert body(wire.sent("POST")[1])["messages"][0]["content"][0]["text"] == "A concise enhanced scene"


@pytest.mark.parametrize("reply", [httpx.Response(404), httpx.Response(429), chat("  ")])
def test_poe_when_primary_enhancer_refuses_or_is_empty_then_gemma_is_used(wire, monkeypatch, png_file, reply):
    monkeypatch.setenv("POE_API_KEY", "poe-key")

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})
        model = body(request)["model"]
        if model == "DeepSeek-V4.1-FlashT":
            return reply
        return chat("fallback scene" if model == "Gemma-4-31B" else "https://cdn.test/video.mp4")

    wire.handler = handler
    generate("i2v", "initial", backend="poe", images=png_file, enhance=True)
    assert [body(request)["model"] for request in wire.sent("POST")] == [
        "DeepSeek-V4.1-FlashT",
        "Gemma-4-31B",
        "Wan-2.6-N",
    ]
    assert body(wire.sent("POST")[-1])["messages"][0]["content"][0]["text"] == "fallback scene"


def test_poe_when_both_enhancers_empty_then_no_video_submission(wire, monkeypatch, png_file):
    monkeypatch.setenv("POE_API_KEY", "poe-key")
    wire.handler = lambda request: chat("")
    with pytest.raises(BackendError, match="empty enhanced prompt"):
        generate("i2v", "initial", backend="poe", images=png_file, enhance=True)
    assert [body(request)["model"] for request in wire.sent("POST")] == ["DeepSeek-V4.1-FlashT", "Gemma-4-31B"]


@pytest.mark.parametrize("reply", [httpx.Response(503), httpx.Response(200, json={"id": "still-running"})])
def test_poe_when_enhancer_outcome_is_uncertain_then_no_fallback(wire, monkeypatch, png_file, reply):
    monkeypatch.setenv("POE_API_KEY", "poe-key")
    wire.handler = lambda request: reply
    with pytest.raises(BackendError, match="may have been accepted"):
        generate("i2v", "initial", backend="poe", images=png_file, enhance=True)
    assert len(wire.requests) == 1


def test_poe_when_dry_run_then_no_key_or_request(wire, png_file):
    result = generate("i2v", "move", backend="poe", images=png_file, dry_run=True)
    assert result.raw["payload"]["model"] == "Wan-2.6-N"
    assert wire.requests == []


def test_poe_when_url_input_is_dry_run_then_no_download(wire):
    result = generate("i2v", "move", backend="poe", images="https://input.test/image.png", dry_run=True)
    attachment = result.raw["payload"]["messages"][0]["content"][1]
    assert attachment["image_url"]["url"] == "<input image data URI>"
    assert wire.requests == []


def test_poe_when_enhance_is_not_boolean_then_rejected(wire, png_file):
    with pytest.raises(BackendError, match="enhance must be true or false"):
        generate("i2v", "move", backend="poe", images=png_file, enhance="false")
    assert wire.requests == []


def test_poe_when_key_missing_then_named(wire, png_file):
    with pytest.raises(BackendError, match="POE_API_KEY"):
        generate("i2v", "move", backend="poe", images=png_file)
    assert wire.requests == []


def test_poe_when_http_error_then_sent_once(wire, monkeypatch, png_file):
    monkeypatch.setenv("POE_API_KEY", "POESECRET")
    wire.handler = lambda request: httpx.Response(500, text=f"failed {request.headers['authorization']}")
    with pytest.raises(BackendError, match="may have been accepted") as caught:
        generate("i2v", "move", backend="poe", images=png_file)
    assert "POESECRET" not in str(caught.value)
    assert len(wire.requests) == 1


def test_poe_when_response_has_no_video_then_clear_error(wire, monkeypatch, png_file):
    monkeypatch.setenv("POE_API_KEY", "poe-key")
    wire.handler = lambda request: chat("No video was produced")
    with pytest.raises(BackendError, match="returned no video"):
        generate("i2v", "move", backend="poe", images=png_file)


def test_poe_when_response_echoes_key_then_error_redacts_before_truncating(wire, monkeypatch, png_file):
    monkeypatch.setenv("POE_API_KEY", "POESECRET")
    wire.handler = lambda request: chat("x" * 495 + "POESECRET")
    with pytest.raises(BackendError) as caught:
        generate("i2v", "move", backend="poe", images=png_file)
    assert "POESECRET" not in str(caught.value)
    assert "***" in str(caught.value)


def test_poe_when_fake_video_then_leave_target_intact(wire, monkeypatch, png_file, tmp_path):
    monkeypatch.setenv("POE_API_KEY", "poe-key")
    target = tmp_path / "out.mp4"
    target.write_bytes(b"old")
    wire.handler = lambda request: (
        chat("https://cdn.test/video.mp4")
        if request.method == "POST"
        else httpx.Response(200, content=b"not a video", headers={"content-type": "video/mp4"})
    )
    with pytest.raises(BackendError, match="Expected video"):
        generate("i2v", "move", backend="poe", images=png_file, output=target, overwrite=True)
    assert target.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.part"))
