# this_file: tests/test_backends_rest.py
"""The openai, gemini and chutes backends against realistic provider responses."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from tests.conftest import PNG
from twat_genai import BackendError, generate
from twat_genai.backends import _http

B64 = base64.b64encode(PNG).decode()
MP4 = b"\0\0\0\x18ftypisom" + b"frames"


def body(request: httpx.Request) -> dict:
    return json.loads(request.content)


def answer(**payload):
    return lambda request: httpx.Response(200, json=payload)


# --- openai ---


def test_openai_when_b64_answer_then_file_saved(wire, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    wire.handler = answer(data=[{"b64_json": B64}], usage={"total_tokens": 9})
    result = generate("t2i", "a cat", backend="openai", model="gpt", size="1024x768", output_format="jpg")
    sent = wire.requests[0]
    assert str(sent.url) == "https://api.openai.com/v1/images/generations"
    assert sent.headers["authorization"] == "Bearer sk-test"
    assert body(sent) == {"model": "gpt-image-2", "prompt": "a cat", "size": "1024x768", "output_format": "jpeg"}
    assert result.files == (tmp_path / "a-cat.png",)
    assert result.files[0].read_bytes() == PNG
    assert result.raw["usage"] == {"total_tokens": 9}


def test_openai_when_base_url_is_set_then_used(wire, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.test/v1/")
    result = generate("t2i", "a", backend="openai", model="other", size="auto", dry_run=True)
    assert result.raw["url"] == "https://proxy.test/v1/images/generations"
    assert result.raw["payload"] == {"model": "other", "prompt": "a", "size": "auto"}


def test_openai_when_no_answer_then_sent_once(wire, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def hang(request):
        raise httpx.ReadTimeout("slow")

    wire.handler = hang
    with pytest.raises(BackendError, match="may have been accepted"):
        generate("t2i", "a", backend="openai")
    assert len(wire.requests) == 1


def test_post_when_error_echoes_the_key_then_redacted(wire, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "OPENAISECRET")
    prefix = "x" * (_http.ERROR_CHARS - 14)
    wire.handler = lambda request: httpx.Response(401, text=prefix + request.headers["authorization"])
    with pytest.raises(BackendError, match=r"Bearer \*\*\*") as caught:
        generate("t2i", "a", backend="openai")
    assert "OPENAI" not in str(caught.value), "redact before truncating a message in the middle of a key"


@pytest.mark.parametrize(
    ("backend", "mime"), [("openai", "text/html"), ("chutes", "application/json"), ("chutes", "text/html")]
)
def test_generate_when_paid_answer_is_unreadable_then_redacted_evidence(wire, monkeypatch, backend, mime):
    monkeypatch.setenv(f"{backend.upper()}_API_KEY", "TOPSECRET")
    wire.handler = lambda request: httpx.Response(200, text="<html>failed TOPSECRET", headers={"content-type": mime})
    with pytest.raises(BackendError, match="may have been accepted") as caught:
        generate("t2i", "a", backend=backend)
    assert str(caught.value).count("<html>failed ***") == 1
    assert "TOPSECRET" not in str(caught.value)
    assert len(wire.requests) == 1


@pytest.mark.parametrize("backend", ["openai", "chutes", "gemini"])
def test_generate_when_unrecognised_answer_then_compact_evidence(wire, monkeypatch, backend):
    monkeypatch.setenv(f"{backend.upper()}_API_KEY", "TOPSECRET")
    wire.handler = answer(result={"media": "https://cdn.test/paid.png", "key": "TOPSECRET", "extra": "a" * 5000})
    with pytest.raises(BackendError, match=r"returned no (media|image)") as caught:
        generate("t2i", "a", backend=backend)
    message = str(caught.value)
    assert "https://cdn.test/paid.png" in message
    assert "TOPSECRET" not in message and len(message) < 5000


# --- gemini ---


def gemini_answer(*parts, reason="STOP"):
    return answer(candidates=[{"content": {"parts": list(parts)}, "finishReason": reason}])


def test_gemini_when_two_images_then_sent_in_order_and_saved(wire, monkeypatch, png_file, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    second = tmp_path / "second.jpg"
    second.write_bytes(b"\xff\xd8\xff\xe0")
    draft = {"thought": True, "inlineData": {"mimeType": "image/png", "data": "AAAA"}}
    wire.handler = gemini_answer(draft, {"text": "Here"}, {"inlineData": {"mimeType": "image/png", "data": B64}})
    result = generate(
        "i2i",
        "relight",
        backend="gemini",
        images=[png_file, second],
        model="pro3",
        aspect_ratio="16:9",
        image_size="2k",
    )
    sent = wire.requests[0]
    assert sent.url.path.endswith("/models/gemini-3-pro-image-preview:generateContent")
    assert sent.url.query == b"", "the key must not be in the URL"
    assert sent.headers["x-goog-api-key"] == "g-key"
    parts = body(sent)["contents"][0]["parts"]
    assert parts[0] == {"text": "relight"}
    assert [part["inlineData"]["mimeType"] for part in parts[1:]] == ["image/png", "image/jpeg"]
    config = body(sent)["generationConfig"]
    assert config == {
        "responseModalities": ["IMAGE", "TEXT"],
        "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
    }
    assert len(result.files) == 1, "the thinking draft is not a result"
    assert result.files[0].read_bytes() == PNG


def test_gemini_when_params_given_then_merged_into_config():
    raw = generate("t2i", "a", backend="gemini", thinking_level="LOW", seed=7, dry_run=True).raw
    config = raw["payload"]["generationConfig"]
    assert config == {"responseModalities": ["IMAGE", "TEXT"], "thinkingConfig": {"thinkingLevel": "LOW"}, "seed": 7}
    assert "gemini-3.1-flash-image-preview" in raw["url"]


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (gemini_answer({"text": "I cannot draw that"}, reason="SAFETY"), "SAFETY; I cannot draw that"),
        (answer(promptFeedback={"blockReason": "PROHIBITED_CONTENT"}), "PROHIBITED_CONTENT"),
        (answer(), "no reason given"),
    ],
)
def test_gemini_when_no_image_then_reason_is_shown(wire, monkeypatch, handler, message):
    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    wire.handler = handler
    with pytest.raises(BackendError, match=message):
        generate("t2i", "a", backend="gemini")


# --- chutes ---


def test_chutes_when_raw_image_bytes_then_saved(wire, monkeypatch):
    monkeypatch.setenv("CHUTES_API_TOKEN", "c-key")
    wire.handler = lambda request: httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
    result = generate("t2i", "a castle", backend="chutes", model="FLUX.1-dev", size="1024x768", seed=4)
    sent = wire.requests[0]
    assert sent.url.host == "image.chutes.ai"
    assert sent.headers["authorization"] == "Bearer c-key"
    assert body(sent) == {"model": "FLUX.1-dev", "prompt": "a castle", "width": 1024, "height": 768, "seed": 4}
    assert result.files[0].read_bytes() == PNG


@pytest.mark.parametrize(
    ("content", "mime"), [(b"<html>maintenance</html>", "text/html"), (b"plain words", ""), (b"", "image/png")]
)
def test_chutes_when_answer_is_not_media_then_nothing_saved(wire, monkeypatch, tmp_path, content, mime):
    monkeypatch.setenv("CHUTES_API_KEY", "c-key")
    wire.handler = lambda request: httpx.Response(200, content=content, headers={"content-type": mime})
    with pytest.raises(BackendError, match="Expected media"):
        generate("t2i", "a", backend="chutes")
    assert list(tmp_path.iterdir()) == []


def test_chutes_when_json_url_then_downloaded(wire, monkeypatch):
    monkeypatch.setenv("CHUTES_API_KEY", "c-key")

    def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json={"videos": [{"url": "https://cdn.test/v.mp4"}]})
        assert "authorization" not in request.headers, "the key must not go to the CDN"
        return httpx.Response(200, content=MP4)

    wire.handler = handler
    result = generate("t2v", "waves", backend="chutes")
    assert "text2video" in str(wire.requests[0].url)
    assert result.urls == ("https://cdn.test/v.mp4",)
    assert result.files[0].name == "waves.mp4"


@pytest.mark.parametrize(
    ("operation", "count", "model", "path", "fields"),
    [
        ("i2i", 1, None, "chutes-hidream-edit", {"prompt", "image_b64"}),
        ("i2i", 1, "rembg", "/remove", {"image_b64"}),
        ("i2v", 1, None, "/image2video", {"prompt", "img_b64_first"}),
        ("i2v", 2, None, "/flf2video", {"prompt", "img_b64_first", "img_b64_last"}),
        ("t2i", 0, "hidream", "chutes-hidream.", {"prompt"}),
    ],
)
def test_chutes_when_operation_given_then_endpoint_and_fields(png_file, operation, count, model, path, fields):
    result = generate(operation, "a", backend="chutes", images=[png_file] * count, model=model, dry_run=True)
    assert path in result.raw["url"]
    assert set(result.raw["payload"]) == fields
    assert result.raw["payload"].get("image_b64", B64) == B64, "bare base64, without a data: prefix"


@pytest.mark.parametrize(
    ("operation", "count", "model", "message"),
    [
        ("i2i", 1, "skyreels", "choose one of: hidream-edit, rembg"),
        ("i2i", 2, None, "at most 1"),
        ("i2v", 1, "wan-flf2v", "needs 2 images"),
        ("t2i", 1, None, "at most 0"),
    ],
)
def test_chutes_when_mismatched_then_backend_error(png_file, operation, count, model, message):
    with pytest.raises(BackendError, match=message):
        generate(operation, "a", backend="chutes", images=[png_file] * count, model=model)


# --- all backends ---


@pytest.mark.parametrize("backend", ["openai", "gemini", "chutes", "fal"])  # add yours
def test_generate_when_dry_run_then_no_key_and_no_network(wire, tmp_path, backend):
    result = generate("t2i", "a", backend=backend, dry_run=True)
    assert result.raw["dry_run"] is True
    assert result.raw["payload"]["prompt" if backend != "gemini" else "contents"]
    assert (wire.requests, list(tmp_path.iterdir())) == ([], [])


@pytest.mark.parametrize("backend", ["openai", "gemini", "chutes", "fal"])
def test_generate_when_key_is_missing_then_variable_is_named(wire, backend):
    with pytest.raises(BackendError, match=r"No API key\. Set \w+_KEY"):
        generate("t2i", "a", backend=backend)
    assert wire.requests == []


def test_openai_when_inpainting_then_multipart_edit_and_saved_image(wire, monkeypatch, png_file, tmp_path):
    mask = tmp_path / "mask.png"
    mask.write_bytes(PNG + b"mask")
    monkeypatch.setenv("OPENAI_API_KEY", "edit-key")
    wire.handler = answer(data=[{"b64_json": B64}])
    result = generate("i2i", "draw a kite", backend="openai", images=png_file, mask=mask, quality="high")
    (sent,) = wire.requests
    assert sent.url.path == "/v1/images/edits"
    assert sent.headers["authorization"] == "Bearer edit-key"
    assert b'name="image"; filename="input.png"' in sent.content and PNG in sent.content
    assert b'name="mask"; filename="mask.png"' in sent.content and mask.read_bytes() in sent.content
    for field in (b"gpt-image-1", b"draw a kite", b"high"):
        assert field in sent.content
    assert result.files[0].read_bytes() == PNG


def test_openai_when_edit_option_is_none_then_field_omitted(wire, monkeypatch, png_file):
    monkeypatch.setenv("OPENAI_API_KEY", "edit-key")
    wire.handler = answer(data=[{"b64_json": B64}])
    generate("i2i", "waves", backend="openai", images=png_file, background=None, output_compression=0)
    (sent,) = wire.requests
    assert b'name="background"' not in sent.content
    assert b'name="output_compression"' in sent.content


def test_openai_when_mask_invalid_or_edit_preview_then_no_request(wire, png_file):
    with pytest.raises(BackendError, match="mask"):
        generate("t2i", "test", backend="openai", mask=png_file, dry_run=True)
    with pytest.raises(BackendError, match="Cannot read input"):
        generate("i2i", "test", backend="openai", images=png_file, mask="missing.png", dry_run=True)
    url = "https://cdn.test/image.png"
    raw = generate("i2i", "test", backend="openai", images=url, mask=png_file, dry_run=True).raw
    assert raw["url"].endswith("/images/edits")
    assert raw["payload"]["image"] == url and raw["payload"]["mask"] == png_file
    assert not wire.requests


@pytest.mark.parametrize("model", [None, "nano"])
def test_gemini_when_relighting_then_labelled_images_and_script_defaults(wire, monkeypatch, png_file, tmp_path, model):
    second = tmp_path / "lighting.jpg"
    second.write_bytes(b"\xff\xd8\xff\xe0")
    monkeypatch.setenv("GEMINI_API_KEY", "relight-key")
    wire.handler = gemini_answer({"inlineData": {"mimeType": "image/png", "data": B64}})
    result = generate("i2i", "use warm light", backend="gemini", images=[png_file, second], relight=True, model=model)
    (sent,) = wire.requests
    assert sent.url.path.endswith("/models/gemini-3.1-flash-image:generateContent")
    payload = body(sent)
    first, subject, second_label, reference, prompt = payload["contents"][0]["parts"]
    assert first["text"] == "Image 1: subject whose identity and pose must be preserved"
    assert second_label["text"] == "Image 2: lighting and color reference only"
    assert [part["inlineData"]["mimeType"] for part in (subject, reference)] == ["image/png", "image/jpeg"]
    assert prompt == {"text": "use warm light"}
    assert payload["generationConfig"] == {
        "responseModalities": ["IMAGE", "TEXT"],
        "imageConfig": {"imageSize": "4K", "aspectRatio": "9:16"},
        "thinkingConfig": {"thinkingLevel": "MINIMAL"},
    }
    assert result.files[0].read_bytes() == PNG


def test_gemini_when_relight_preview_then_no_fetch_or_thinking_for_pro(wire, png_file):
    raw = generate(
        "i2i",
        "test",
        backend="gemini",
        images=[png_file, "https://cdn.test/light"],
        relight=True,
        model="pro3",
        aspect="4:3",
        quality="2k",
        thinking="HIGH",
        dry_run=True,
    ).raw
    assert raw["payload"]["generationConfig"] == {
        "responseModalities": ["IMAGE", "TEXT"],
        "imageConfig": {"imageSize": "2K", "aspectRatio": "4:3"},
    }
    assert not wire.requests


@pytest.mark.parametrize(("count", "params"), [(1, {}), (3, {}), (2, {"quality": "8K"}), (2, {"thinking": "off"})])
def test_gemini_when_relight_invalid_then_no_request(wire, png_file, count, params):
    with pytest.raises(BackendError, match=r"two images|quality|thinking"):
        generate("i2i", "test", backend="gemini", images=[png_file] * count, relight=True, dry_run=True, **params)
    assert not wire.requests


def test_gemini_when_generated_name_matches_input_then_save_inline_result(wire, monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    source = tmp_path / "a-cat.png"
    source.write_bytes(PNG + b"original")
    wire.handler = gemini_answer({"inlineData": {"mimeType": "image/png", "data": B64}})
    result = generate("i2i", "a cat", backend="gemini", images=source, overwrite=True)
    assert result.files == (tmp_path / "a-cat-2.png",)
    assert result.files[0].read_bytes() == PNG
    assert source.read_bytes() == PNG + b"original"
    assert len(wire.sent("POST")) == 1
