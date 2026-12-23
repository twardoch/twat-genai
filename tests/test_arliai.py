# this_file: tests/test_arliai.py
"""ArliAI SDAPI requests and responses."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from tests.conftest import PNG
from twat_genai import BackendError, generate, list_models

B64 = base64.b64encode(PNG).decode()


def body(request: httpx.Request) -> dict:
    """Decode one recorded JSON request."""
    return json.loads(request.content)


@pytest.mark.parametrize(
    ("operation", "use_image", "endpoint", "extra"),
    [
        ("t2i", False, "txt2img", {}),
        ("i2i", True, "img2img", {"denoising_strength": 0.75, "init_images": [B64]}),
    ],
)
def test_arliai_when_operation_given_then_payload_and_image_saved(
    wire, monkeypatch, png_file, tmp_path, operation, use_image, endpoint, extra
):
    monkeypatch.setenv("ARLIAI_API_KEY", "arli-key")
    wire.handler = lambda request: httpx.Response(200, json={"images": [B64], "info": "done"})
    result = generate(
        operation,
        "a lighthouse",
        backend="arliai",
        images=(png_file,) if use_image else (),
        model="checkpoint.safetensors",
        dim="16:9",
        steps=12,
    )

    sent = wire.requests[0]
    assert sent.url.path == f"/sdapi/v1/{endpoint}"
    assert sent.headers["authorization"] == "Bearer arli-key"
    assert body(sent) == {
        "prompt": "a lighthouse",
        "sd_model_checkpoint": "checkpoint.safetensors",
        "negative_prompt": "ugly, blurry, low quality, text, watermark"
        if operation == "i2i"
        else "ugly, blurry, low quality",
        "steps": 12,
        "sampler_name": "DPM++ 2M Karras",
        "width": 1024,
        "height": 576,
        "seed": -1,
        "cfg_scale": 7.0,
        **extra,
    }
    assert result.files == (tmp_path / "a-lighthouse.png",)
    assert result.files[0].read_bytes() == PNG
    assert result.raw["info"] == "done"


def test_arliai_when_model_omitted_then_first_checkpoint_is_used(wire, monkeypatch):
    monkeypatch.setenv("ARLIAI_API_TOKEN", "arli-token")

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json=[{"title": "first"}, {"model_name": "second"}])
        return httpx.Response(200, json={"images": [B64]})

    wire.handler = handler
    generate("t2i", "a", backend="arliai")
    assert [request.method for request in wire.requests] == ["GET", "POST"]
    assert body(wire.requests[1])["sd_model_checkpoint"] == "first"


@pytest.mark.parametrize("status", [404, 500, 200])
def test_arliai_when_primary_model_list_fails_then_fallback_is_used(wire, monkeypatch, status):
    monkeypatch.setenv("ARLIAI_API_KEY", "arli-key")

    def handler(request):
        if request.url.path == "/sdapi/v1/sd-models":
            return httpx.Response(status, text="<html>Unavailable</html>")
        return httpx.Response(200, json={"data": [{"model_name": "fallback", "echo": "arli-key"}]})

    wire.handler = handler
    assert list_models("arliai") == [{"model_name": "fallback", "echo": "***", "id": "fallback"}]
    attempts = 3 if status == 500 else 1
    assert [request.url.path for request in wire.requests] == ["/sdapi/v1/sd-models"] * attempts + [
        "/v1/models/image-models"
    ]


def test_arliai_when_both_model_routes_are_unavailable_then_error(wire, monkeypatch):
    monkeypatch.setenv("ARLIAI_API_KEY", "arli-key")
    wire.handler = lambda request: httpx.Response(503)
    with pytest.raises(BackendError, match="HTTP 503"):
        list_models("arliai")
    assert {request.url.path for request in wire.requests} == {"/sdapi/v1/sd-models", "/v1/models/image-models"}


@pytest.mark.parametrize("status", [401, 403])
def test_arliai_when_auth_fails_then_no_fallback(wire, monkeypatch, status):
    monkeypatch.setenv("ARLIAI_API_KEY", "arli-key")
    wire.handler = lambda request: httpx.Response(status)
    with pytest.raises(BackendError, match=f"HTTP {status}"):
        list_models("arliai")
    assert len(wire.requests) == 1


def test_arliai_when_dry_run_then_no_key_or_request(wire):
    result = generate("t2i", "a", backend="arliai", dry_run=True)
    assert result.raw["payload"]["sd_model_checkpoint"] == "<first ArliAI checkpoint>"
    assert wire.requests == []


def test_arliai_when_url_input_is_dry_run_then_no_download(wire):
    result = generate("i2i", "a", backend="arliai", images="https://input.test/image.png", dry_run=True)
    assert result.raw["payload"]["init_images"] == ["<base64 input image>"]
    assert wire.requests == []


def test_arliai_when_size_given_then_dimensions_are_sent(wire):
    result = generate("t2i", "a", backend="arliai", model="checkpoint", size="640x480", dry_run=True)
    assert (result.raw["payload"]["width"], result.raw["payload"]["height"]) == (640, 480)
    assert wire.requests == []


def test_arliai_when_key_missing_then_named(wire):
    with pytest.raises(BackendError, match="ARLIAI_API_KEY or ARLIAI_API_TOKEN"):
        generate("t2i", "a", backend="arliai", model="checkpoint")
    assert wire.requests == []


def test_arliai_when_http_error_then_key_is_redacted(wire, monkeypatch):
    monkeypatch.setenv("ARLIAI_API_KEY", "ARLIAISECRET")
    wire.handler = lambda request: httpx.Response(401, text=f"bad {request.headers['authorization']}")
    with pytest.raises(BackendError, match=r"bad Bearer \*\*\*") as caught:
        generate("t2i", "a", backend="arliai", model="checkpoint")
    assert "ARLIAISECRET" not in str(caught.value)
    assert len(wire.requests) == 1


@pytest.mark.parametrize("images", [None, "bad", 13])
def test_arliai_when_malformed_images_then_backend_error(wire, monkeypatch, images):
    monkeypatch.setenv("ARLIAI_API_KEY", "arli-key")
    wire.handler = lambda request: httpx.Response(200, json={"images": images})
    with pytest.raises(BackendError, match="no media"):
        generate("t2i", "test", backend="arliai", model="checkpoint")
    assert len(wire.requests) == 1
