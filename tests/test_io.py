# this_file: tests/test_io.py
"""Prompts, keys, sizes, input images and output files."""

from __future__ import annotations

import base64

import httpx
import pytest

from tests.conftest import PNG
from twat_genai.backends import _io
from twat_genai.backends.base import BackendError, MediaRequest


def request(**kwargs) -> MediaRequest:
    return MediaRequest(**{"operation": "t2i", "prompt": "A Red Panda, in the snow at dusk today"} | kwargs)


def test_combine_prompt_when_file_and_text_then_file_first(tmp_path):
    path = tmp_path / "prompt.txt"
    path.write_text("Zażółć\n", encoding="utf-8")
    assert _io.combine_prompt("more", path) == "Zażółć\n\nmore"
    assert _io.combine_prompt(None, path) == "Zażółć"
    assert _io.combine_prompt(None, None) == ""
    with pytest.raises(BackendError, match="Cannot read prompt file"):
        _io.combine_prompt(None, tmp_path / "missing.txt")


def test_api_key_when_first_is_blank_then_next_is_used(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", " ")
    monkeypatch.setenv("GOOGLE_API_KEY", "g")
    assert _io.api_key("GEMINI_API_KEY", "GOOGLE_API_KEY") == "g"
    with pytest.raises(BackendError, match="Set CHUTES_API_KEY or CHUTES_API_TOKEN"):
        _io.api_key("CHUTES_API_KEY", "CHUTES_API_TOKEN")


@pytest.mark.parametrize(
    ("value", "size"),
    [
        ("1024x768", (1024, 768)),
        ("10X20", (10, 20)),
        ((640, 480), (640, 480)),
        ("16:9", (1024, 576)),
        ("1:1", (1024, 1024)),
    ],
)
def test_parse_size_when_valid(value, size):
    assert _io.parse_size(value) == size


@pytest.mark.parametrize("value", ["", "big", "0x10", "-5x5", "1x2x3", "0:0", "nan:1", 5, (1,), None])
def test_parse_size_when_invalid_then_backend_error(value):
    with pytest.raises(BackendError, match="Invalid size"):
        _io.parse_size(value)


def test_data_uri_when_local_or_remote(wire, png_file):
    expected = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"
    assert _io.data_uri(png_file) == expected
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    assert _io.data_uri("https://cdn.test/x") == expected
    assert _io.to_base64(png_file) == expected.partition(",")[2]


def test_read_media_when_unusable_then_backend_error(tmp_path):
    (tmp_path / "empty.png").touch()
    (tmp_path / "notes.txt").write_text("hello")
    for name, message in [("missing.png", "Cannot read"), ("empty.png", "empty"), ("notes.txt", "not a recognised")]:
        with pytest.raises(BackendError, match=message):
            _io.read_media(str(tmp_path / name))


@pytest.mark.parametrize(
    ("data", "mime"),
    [
        (PNG, "image/png"),
        (b"\xff\xd8\xff\xe0", "image/jpeg"),
        (b"RIFF0000WEBPVP8 ", "image/webp"),
        (b"GIF89a", "image/gif"),
        (b"\0\0\0\x18ftypisom", "video/mp4"),
        (b"\0\0\0\x18ftypavif", "image/avif"),
        (b"\x1a\x45\xdf\xa3", "video/webm"),
        (b"", None),
    ],
)
def test_sniff_mime(data, mime):
    assert _io.sniff_mime(data) == mime


@pytest.mark.parametrize(
    ("payload", "items"),
    [
        ({"images": [{"url": "https://a"}, {"url": "https://b"}]}, ["https://a", "https://b"]),
        ({"image": {"url": "https://a", "width": 1}}, ["https://a"]),
        ({"image": ["https://a", "https://b"]}, ["https://a", "https://b"]),
        ({"url": "https://a", "seed": 1}, ["https://a"]),
        ({"video": {"url": "https://a"}, "url": "https://status"}, ["https://a"]),
        ({"data": [{"b64_json": "QUJD"}]}, ["data:;base64,QUJD"]),
        ({"images": ["A" * 80]}, ["data:;base64," + "A" * 80]),
        ({"output": "not ready"}, []),
        ({"image": {"width": 10}}, []),
        ({}, []),
    ],
)
def test_media_items(payload, items):
    assert _io.media_items(payload) == items


def test_compact_when_long_string_then_shortened():
    assert _io.compact({"a": ["x" * 5000, "short"], "b": 1}) == {
        "a": [f"{'x' * 40}… (5000 characters)", "short"],
        "b": 1,
    }


def test_output_path_when_file_directory_or_default(tmp_path):
    assert _io.output_path(request(), ".png") == tmp_path / "a-red-panda-in-the-snow.png"
    assert _io.output_path(request(output=tmp_path), ".png").parent == tmp_path
    assert _io.output_path(request(output=tmp_path / "new"), ".png") == tmp_path / "new" / "a-red-panda-in-the-snow.png"
    assert _io.output_path(request(output=tmp_path / "x.jpg"), ".png") == tmp_path / "x.jpg"
    assert _io.output_path(request(output=tmp_path / "x.jpg"), ".png", index=2, count=3) == tmp_path / "x-2.jpg"
    assert _io.slug("!!!") == "generated-media"


def test_save_media_when_url_uri_and_bytes_then_typed_by_content(wire, tmp_path):
    wire.handler = lambda request: httpx.Response(
        200, content=b"\xff\xd8\xff\xe0jpeg", headers={"content-type": "image/png"}
    )
    items = ["https://cdn.test/a", _io.make_data_uri(PNG, ""), b"\0\0\0\x18ftypisom...."]
    files, urls = _io.save_media(items, request(output=tmp_path / "new", prompt="cat"))
    assert [path.name for path in files] == ["cat-1.jpg", "cat-2.png", "cat-3.mp4"]
    assert urls == ("https://cdn.test/a",)
    assert files[1].read_bytes() == PNG
    assert len(list((tmp_path / "new").iterdir())) == 3, "no temporary files remain"


def test_save_media_when_name_is_taken_then_next_free_name(tmp_path):
    for _ in range(2):
        _io.save_media([PNG], request(prompt="cat"))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cat-2.png", "cat.png"]
    (tmp_path / "cat.png").write_bytes(b"old")
    files, _ = _io.save_media([PNG], request(prompt="cat", overwrite=True))
    assert files == (tmp_path / "cat.png",)
    assert files[0].read_bytes() == PNG


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, content=b""),
        httpx.Response(200, text="<html>expired</html>", headers={"content-type": "text/html"}),
        httpx.Response(403),
    ],
)
def test_save_media_when_download_fails_then_error_keeps_facts(wire, tmp_path, answer):
    wire.handler = lambda request: answer
    with pytest.raises(BackendError) as caught:
        _io.save_media([PNG, "https://cdn.test/b"], request(prompt="cat"), job_id="job-7")
    message = str(caught.value)
    assert "job-7" in message
    assert "https://cdn.test/b" in message
    assert "cat-1.png" in message
    assert [path.name for path in tmp_path.iterdir()] == ["cat-1.png"], "no temporary or empty files remain"


def test_save_media_when_stream_breaks_then_restarted_from_zero(wire):
    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield PNG + b"partial"
            raise httpx.ReadError("cut")

    answers = iter([httpx.Response(200, stream=Broken()), httpx.Response(200, content=PNG)])
    wire.handler = lambda request: next(answers)
    files, _ = _io.save_media(["https://cdn.test/a"], request())
    assert files[0].read_bytes() == PNG


def test_save_media_when_nothing_or_bad_base64_then_backend_error():
    with pytest.raises(BackendError, match="no media for job 7"):
        _io.save_media([], request(), job_id="7")
    with pytest.raises(BackendError, match="invalid base64"):
        _io.save_media(["data:image/png;base64,@@@"], request())


def test_check_image_count_and_require_extra():
    with pytest.raises(BackendError, match="at most 0"):
        _io.check_image_count(request(images=("a",)), 0)
    with pytest.raises(BackendError, match=r"twat-genai\[local\]"):
        _io.require_extra("no_such_module_here", "local")
