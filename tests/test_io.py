# this_file: tests/test_io.py
"""Prompts, keys, sizes, input images and output files."""

from __future__ import annotations

import base64
import errno
from pathlib import Path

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
        httpx.Response(200, content=b"<error/>", headers={"content-type": "application/xml"}),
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


def test_compact_when_value_contains_a_key_then_redacted(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "my-secret")
    key = _io.api_key("OPENAI_API_KEY")
    result = _io.compact({key: [f"Bearer {key}", "x" * 36 + key + "x" * 2000]})
    assert result["***"][0] == "Bearer ***"
    assert result["***"][1].startswith("x" * 36 + "***")


def test_read_answer_when_key_crosses_cutoff_then_redacted(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "my-secret")
    key = _io.api_key("OPENAI_API_KEY")
    with pytest.raises(BackendError, match=r"\*\*\*") as caught:
        _io.read_answer(httpx.Response(200, text="x" * 495 + key))
    assert "my-se" not in str(caught.value)


def test_save_media_when_local_path_then_copied(tmp_path):
    source = tmp_path / "local.bin"
    source.write_bytes(PNG)
    files, urls = _io.save_media([source], request(prompt="copy"))
    assert files == (tmp_path / "copy.png",)
    assert urls == ()
    assert files[0].read_bytes() == source.read_bytes() == PNG
    assert not files[0].samefile(source)
    with pytest.raises(BackendError, match="missing"):
        _io.save_media([tmp_path / "missing"], request())
    with pytest.raises(BackendError, match="local Path"):
        _io.save_media([str(source)], request())
    assert len(list(tmp_path.iterdir())) == 2


def test_save_media_when_generated_name_aliases_input_then_numbered(tmp_path):
    source = tmp_path / "cat-1.png"
    source.write_bytes(b"keep")
    files, _ = _io.save_media([PNG, PNG], request(prompt="cat", images=(str(source),), overwrite=True))
    assert files == (tmp_path / "cat-1-2.png", tmp_path / "cat-2.png")
    assert [file.read_bytes() for file in files] == [PNG, PNG]
    assert source.read_bytes() == b"keep"


def test_save_media_when_svg_then_svg_suffix(wire):
    wire.handler = lambda request: httpx.Response(200, content=b"<svg/>", headers={"content-type": "image/svg+xml"})
    files, _ = _io.save_media(["https://cdn.test/image"], request())
    assert files[0].suffix == ".svg"


def test_save_media_when_no_media_then_compact_answer(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "my-secret")
    raw = {"result": {"media": "https://cdn/paid.png"}, "key": _io.api_key("FAL_KEY"), "data": "x" * 5000}
    with pytest.raises(BackendError, match=r"https://cdn/paid\.png") as caught:
        _io.save_media([], request(), raw=raw)
    assert "my-secret" not in str(caught.value)
    assert len(str(caught.value)) < 300


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("length", ["1000", None])
def test_download_when_oversize_then_refused_once(wire, tmp_path, monkeypatch, direction, length):
    from twat_genai.backends import _output

    headers = {"content-length": length} if length else {}
    wire.handler = lambda request: httpx.Response(200, stream=httpx.ByteStream(PNG), headers=headers)
    url = "https://cdn.test/large.png"
    limit = 100 if length else 4
    monkeypatch.setattr(_io, "MAX_INPUT_BYTES", limit)
    monkeypatch.setattr(_output, "MAX_OUTPUT_BYTES", limit)
    with pytest.raises(BackendError, match="limit"):
        if direction == "input":
            _io.read_media(url)
        else:
            _io.save_media([url], request())
    assert len(wire.requests) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("direction", ["input", "output"])
def test_download_when_slow_but_progressing_then_finishes(wire, monkeypatch, direction):
    from twat_genai.backends import _http

    now = [0]
    monkeypatch.setattr(_http.time, "monotonic", lambda: now[0])

    class Slow(httpx.SyncByteStream):
        def __iter__(self):
            for byte in PNG:
                now[0] += 20
                yield bytes([byte])

    wire.handler = lambda req: httpx.Response(200, stream=Slow())
    url = "https://cdn.test/slow"
    if direction == "input":
        assert _io.read_media(url)[0] == PNG
    else:
        files, _ = _io.save_media([url], request())
        assert files[0].read_bytes() == PNG
    assert len(wire.requests) == 1


@pytest.mark.parametrize("status", [302, 403])
def test_download_when_redirect_or_error_then_body_not_buffered(wire, monkeypatch, status):
    class Unused(httpx.SyncByteStream):
        def __iter__(self):
            raise AssertionError("An unused response body bypassed the size limit")

    monkeypatch.setattr(_io, "MAX_INPUT_BYTES", len(PNG))
    replies = iter(
        [
            httpx.Response(status, headers={"location": "/final", "content-length": "10000"}, stream=Unused()),
            httpx.Response(200, content=PNG),
        ]
    )
    wire.handler = lambda request: next(replies)
    if status == 302:
        assert _io.read_media("https://cdn.test/a")[0] == PNG
    else:
        with pytest.raises(BackendError, match="403"):
            _io.read_media("https://cdn.test/a")


def test_download_when_first_read_stalls_then_retried(wire, monkeypatch):
    from twat_genai.backends import _http

    now = [0]
    monkeypatch.setattr(_http.time, "monotonic", lambda: now[0])

    def timeout(req):
        if now[0]:
            return httpx.Response(200, content=PNG)
        now[0] += _http.READ_TIMEOUT
        raise httpx.ReadTimeout("slow")

    wire.handler = timeout
    assert _io.read_media("https://cdn.test/a")[0] == PNG
    assert len(wire.requests) == 2


def test_save_media_when_output_aliases_local_result_then_numbered(tmp_path):
    source = tmp_path / "source.png"
    source.write_bytes(PNG)
    target = tmp_path / "out.png"
    target.hardlink_to(source)
    files, _ = _io.save_media([source], request(output=target, overwrite=True))
    assert files == (tmp_path / "out-2.png",)
    assert files[0].read_bytes() == PNG
    assert target.samefile(source)


def test_download_when_content_length_is_invalid_then_backend_error(wire):
    wire.handler = lambda req: httpx.Response(200, stream=httpx.ByteStream(PNG), headers={"content-length": "invalid"})
    with pytest.raises(BackendError, match="Content-Length"):
        _io.read_media("https://cdn.test/a")
    assert len(wire.requests) == 1


def test_image_file_when_local_then_multipart_tuple(png_file):
    assert _io.image_file(png_file) == ("input.png", PNG, "image/png")


def test_image_file_when_video_then_rejected(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"0000ftypisom")
    with pytest.raises(BackendError, match="image"):
        _io.image_file(str(source))


def test_save_media_when_nested_input_occupies_generated_name_then_next_free(tmp_path):
    source = tmp_path / "cat.png"
    source.write_bytes(b"keep")
    (tmp_path / "cat-2.png").touch()
    params = {"references": [{"frames": [[source]]}]}
    files, _ = _io.save_media([PNG], request(prompt="cat", output=tmp_path, overwrite=True, params=params))
    assert files == (tmp_path / "cat-3.png",)
    assert source.read_bytes() == b"keep"


def test_save_media_when_binary_octet_stream_then_preserve_bytes(wire):
    tiff = b"II*\x00\x08\x00\x00\x00"
    wire.handler = lambda req: httpx.Response(200, content=tiff, headers={"content-type": "binary/octet-stream"})
    files, _ = _io.save_media(["https://cdn.test/photo.tif"], request())
    assert files[0].read_bytes() == tiff


def test_save_media_when_short_keys_then_recovery_url_intact(wire, monkeypatch):
    for value in ("x", "example", "secret88"):
        monkeypatch.setenv("OPENAI_API_KEY", value)
        _io.api_key("OPENAI_API_KEY")
    wire.handler = lambda req: httpx.Response(403)
    url = "https://cdn.example/box.png?sig=prefix-secret88&x=1"
    with pytest.raises(BackendError) as caught:
        _io.save_media([url], request())
    assert url.replace("secret88", "***") in str(caught.value)
    assert "secret88" not in str(caught.value)


def test_save_media_when_unparsed_answer_has_long_recovery_url_then_keep_it():
    url = "https://cdn.test/paid.png?signature=" + "a" * 2500
    with pytest.raises(BackendError) as caught:
        _io.save_media([], request(), raw={"result": {"media": url}})
    assert url in str(caught.value)


def test_save_media_when_generated_name_is_directory_then_move_to_next_name(tmp_path):
    (tmp_path / "cat.png").mkdir()
    files, _ = _io.save_media([PNG], request(prompt="cat", overwrite=True))
    assert files == (tmp_path / "cat-2.png",)
    assert (tmp_path / "cat.png").is_dir()


def test_save_media_when_result_url_echoes_key_then_redact_only_key(wire, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret88")
    key = _io.api_key("OPENAI_API_KEY")
    wire.handler = lambda req: httpx.Response(200, content=PNG)
    url = f"https://cdn.example/box.png?sig=prefix-{key}&x=1"
    _, urls = _io.save_media([url], request())
    assert urls == (url.replace(key, "***"),)


def test_save_media_when_identity_check_fails_after_payment_then_keep_both(tmp_path, monkeypatch):
    import os

    def inaccessible(target, source):
        raise PermissionError("cannot stat")

    source = tmp_path / "cat.png"
    source.write_bytes(b"keep")
    monkeypatch.setattr(os.path, "samefile", inaccessible)
    files, _ = _io.save_media([PNG], request(prompt="cat", images=(str(source),), overwrite=True))
    assert files == (tmp_path / "cat-2.png",)
    assert source.read_bytes() == b"keep"


def test_output_when_dangling_symlink_then_refuse_before_payment_and_renumber_after(tmp_path: Path) -> None:
    target = tmp_path / "cat.png"
    target.symlink_to(tmp_path / "missing.png")
    with pytest.raises(BackendError, match="dangling symlink"):
        _io.validate_output(request(output=target, overwrite=True))
    files, _ = _io.save_media([PNG], request(prompt="cat", overwrite=True))
    assert files == (tmp_path / "cat-2.png",)
    assert files[0].read_bytes() == PNG
    assert target.is_symlink()
    assert not (tmp_path / "missing.png").exists()


@pytest.mark.parametrize("taken_by", ["folder", "dangling link"])
def test_save_media_when_open_behaves_as_on_windows_then_move_to_next_name(tmp_path, monkeypatch, taken_by):
    """Windows denies access to a folder, and creates the missing target of a link."""
    target = tmp_path / "cat.png"
    if taken_by == "folder":
        target.mkdir()
    else:
        target.symlink_to(tmp_path / "missing.png")
    path_open = Path.open

    def windows_open(self, mode="r", *args, **kwargs):
        if mode == "xb" and self.is_dir():
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return path_open(self.resolve() if mode == "xb" else self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", windows_open)
    files, _ = _io.save_media([PNG], request(prompt="cat"))
    assert files == (tmp_path / "cat-2.png",)
    assert files[0].read_bytes() == PNG
    assert target.is_dir() or target.is_symlink()
    assert not (tmp_path / "missing.png").exists()
