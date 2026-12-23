# this_file: tests/test_pollinations.py
"""Pollinations generation is a paid GET, even when the response is lost."""

from __future__ import annotations

import httpx
import pytest

from tests.conftest import PNG
from twat_genai import BackendError, generate, list_models, query


def test_pollinations_when_models_then_only_image_outputs(wire):
    rows = [{"name": "flux", "output_modalities": ["image"]}, {"name": "clip", "output_modalities": ["video"]}]
    wire.handler = lambda request: httpx.Response(200, json=rows)
    assert list_models("pollinations") == [dict(rows[0], id="flux")]
    assert str(wire.requests[0].url) == "https://gen.pollinations.ai/image/models"
    assert "authorization" not in wire.requests[0].headers


def test_pollinations_when_text_then_escaped_prompt_and_image(wire, monkeypatch):
    monkeypatch.setenv("POLLINATIONS_API_TOKEN", "test-token")
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    result = generate("t2i", "a/b #?", backend="pollinations")
    (sent,) = wire.requests
    assert sent.method == "GET"
    assert str(sent.url).split("?")[0] == "https://gen.pollinations.ai/image/a%2Fb%20%23%3F"
    assert sent.headers["authorization"] == "Bearer test-token"
    assert dict(sent.url.params) == {
        "width": "1024",
        "height": "1024",
        "seed": "-1",
        "enhance": "false",
        "transparent": "false",
        "model": "flux",
    }
    assert result.files[0].read_bytes() == PNG


def test_pollinations_when_local_then_single_upload_before_get(wire, monkeypatch, png_file):
    monkeypatch.setenv("POLLINATIONS_ENTER_API_KEY", "test-key")
    link = "https://cdn.test/src.png"
    replies = iter([httpx.Response(200, json={"url": link}), httpx.Response(200, content=PNG)])
    wire.handler = lambda request: next(replies)
    result = generate("i2i", "a", backend="pollinations", images=png_file, model="edit", dim="16:9", enhance=True)
    upload, sent = wire.requests
    assert upload.method == "POST" and str(upload.url) == "https://media.pollinations.ai/upload"
    assert b'name="file"; filename="input.png"' in upload.content and PNG in upload.content
    assert sent.method == "GET"
    assert dict(sent.url.params) == {
        "model": "edit",
        "image": link,
        "width": "1024",
        "height": "576",
        "enhance": "true",
        "transparent": "false",
        "seed": "-1",
    }
    assert result.files[0].read_bytes() == PNG


def test_pollinations_when_remote_then_pass_url_without_upload(wire, monkeypatch):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    link = "https://cdn.test/src.jpg?x=3&y=4"
    generate("i2i", "a", backend="pollinations", images=link)
    (sent,) = wire.requests
    assert sent.url.params["image"] == link


def test_pollinations_when_dry_or_missing_key_then_no_http(wire, png_file):
    raw = generate("i2i", "a", backend="pollinations", images=png_file, dry_run=True).raw
    assert raw["payload"]["image"] and raw["payload"]["model"] == "flux"
    with pytest.raises(BackendError, match="POLLINATIONS_API_KEY"):
        generate("t2i", "a", backend="pollinations")
    with pytest.raises(BackendError, match="no resumable jobs"):
        query("pollinations", "123")
    assert not wire.requests


@pytest.mark.parametrize("status", [307, 401, 503, None])
def test_pollinations_when_rejected_or_lost_then_no_repeat(wire, monkeypatch, status):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")

    def refuse(request):
        if status is None:
            raise httpx.ReadTimeout("test-key")
        return httpx.Response(status, text="test-key", headers={"location": "/retry"})

    wire.handler = refuse
    with pytest.raises(BackendError, match=f"HTTP {status}" if status else "may have been accepted") as error:
        generate("t2i", "test", backend="pollinations")
    assert len(wire.requests) == 1 and "test-key" not in str(error.value)


@pytest.mark.parametrize(
    "options", [{"width": 0}, {"height": -1}, {"timeout": 0}, {"enhance": "no"}, {"transparent": 1}, {"safe": "false"}]
)
def test_pollinations_when_invalid_options_then_no_upload(wire, png_file, options):
    with pytest.raises(BackendError, match=r"size|timeout|true or false"):
        generate("i2i", "test", backend="pollinations", images=png_file, dry_run=True, **options)
    assert not wire.requests


def test_pollinations_when_upload_redirects_then_no_generation(wire, monkeypatch, png_file):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    wire.handler = lambda request: httpx.Response(307, headers={"location": "https://other.test/"})
    with pytest.raises(BackendError, match="HTTP 307"):
        generate("i2i", "test", backend="pollinations", images=png_file)
    assert [r.method for r in wire.requests] == ["POST"]
