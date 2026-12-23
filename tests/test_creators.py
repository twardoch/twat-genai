# this_file: tests/test_creators.py
"""Exact requests, reference uploads and status payloads."""

import json
import subprocess
from unittest.mock import Mock

import httpx
import pytest

from tests.conftest import PNG
from twat_genai import BackendError, generate, list_models, query

URL = "https://media.test/image.png"


@pytest.fixture
def child(monkeypatch, wire):
    def respond(*results):
        process = Mock(side_effect=[subprocess.CompletedProcess([], 0, json.dumps(r), "") for r in results])
        monkeypatch.setattr("twat_genai.backends._mcp._execute", process)
        return process

    monkeypatch.setattr("shutil.which", lambda exe: exe)
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    return respond


@pytest.mark.parametrize("op", ["t2i", "i2i", "t2v", "i2v"])
def test_higgsfield(child, op):
    video = op.endswith("v")
    refs = op.startswith("i")
    proc = child(
        *([{"media_id": "ref"}] if refs else []),
        {"structuredContent": {"jobs": [{"jobId": "abc"}]}},
        {"generation": {"status": "completed", "results": {"rawUrl": URL, "url": "https://thumb"}}},
    )
    result = generate(op, "test", backend="higgsfield", images=[URL] if refs else [], dim="1920x1080")
    prefix = ["mcx-higgsfield", "--json"]
    if refs:
        assert proc.call_args_list[0].args[0] == [
            *prefix,
            "higgsfield--media-import-url",
            "--type",
            "image",
            "--url",
            URL,
        ]
    params = {"prompt": "test", "model": "seedance_2_0" if video else "nano_banana_2_1", "aspect_ratio": "16:9"}
    if refs:
        params["medias"] = [{"value": "ref", "role": "start_image" if video else "image_references"}]
    assert proc.call_args_list[-2].args[0] == [
        *prefix,
        "higgsfield--generate-" + ("video" if video else "image"),
        "--params",
        json.dumps(params),
    ]
    assert proc.call_args.args[0] == [*prefix, "higgsfield--job-status", "--job-id", "abc"]
    assert result.urls == (URL,) and result.files[0].read_bytes() == PNG


@pytest.mark.parametrize("op", ["t2i", "i2i", "t2v", "i2v"])
def test_magnific(child, op):
    video = op.endswith("v")
    refs = op.startswith("i")
    proc = child(
        *([{"uploads": [{"identifier": "ref"}]}] if refs else []),
        {"creations": [{"identifier": "abc"}]},
        {"allTerminal": True, "results": [{"status": "completed", "results": {"url": URL}}]},
    )
    result = generate(op, "test", backend="magnific", images=[URL] if refs else [])
    prefix = ["mcx-magnific", "--json"]
    if refs:
        assert proc.call_args_list[0].args[0] == [*prefix, "magnific--creations-upload-image", "--url", URL]
    args = ["magnific--video-generate" if video else "magnific--images-generate", "--prompt", "test"]
    args += ["--duration", "5"] if video else ["--count", "1"]
    if refs:
        args += (
            ["--keyframes", json.dumps({"start": {"type": "image", "url": "ref"}})]
            if video
            else ["--references", json.dumps([{"type": "image", "identifier": "ref"}])]
        )
    assert proc.call_args_list[-2].args[0] == prefix + args
    assert proc.call_args.args[0] == [
        *prefix,
        "magnific--creations-wait",
        "--identifiers",
        '["abc"]',
        "--timeout-seconds",
        "1",
    ]
    assert result.urls == (URL,)


@pytest.mark.parametrize("op", ["t2v", "i2v"])
def test_heygen(child, op):
    proc = child({"video_id": "abc"}, {"status": "success", "video_url": URL})
    result = generate(op, "test", backend="heygen", images=[URL] if op == "i2v" else [], voice_id="voice")
    args = (
        ["heygen--create-video-from-image", "--image", URL, "--motion-prompt", "test"]
        if op == "i2v"
        else ["heygen--create-video-agent", "--mode", "generate", "--prompt", "test"]
    )
    assert proc.call_args_list[0].args[0] == ["mcx-heygen", *args, "--voice-id", "voice"]
    assert proc.call_args.args[0] == ["mcx-heygen", "heygen--get-video", "--video-id", "abc"]
    assert result.urls == (URL,)


@pytest.mark.parametrize(
    ("backend", "prep", "done"),
    [
        ("heygen", {"asset_id": "ref", "upload_url": URL}, {}),
        ("higgsfield", {"uploads": [{"media_id": "ref", "upload_url": URL}]}, {}),
        ("magnific", {"uploads": [{"directUploadUrl": URL, "path": "one"}]}, {"creation": {"identifier": "ref"}}),
    ],
)
def test_local_upload(child, backend, prep, done, wire, png_file):
    proc = child(prep, done, {"job_id": "abc"})
    result = generate("i2v", "test", backend=backend, images=png_file, wait=False)
    assert result.job_id == "i2v:abc" and proc.call_count == 3
    assert wire.sent("PUT")[0].content == PNG
    assert "ref" in str(proc.call_args.args[0])


def test_higgsfield_pages_and_text_ids(child):
    child(
        {"items": [{"id": "z", "output_type": "image"}], "next_page_token": "next"},
        {"items": [{"id": "a", "output_type": "video"}]},
    )
    assert [r["id"] for r in list_models("higgsfield")] == ["a", "z"]
    uuid = "abcdefab-0123-4567-89ab-0123456789ab"
    child({"structuredContent": {"media_id": "bad"}, "content": [{"type": "text", "text": "Jobs\n- " + uuid}]})
    assert generate("t2i", "p", backend="higgsfield", wait=False).job_id == "t2i:" + uuid


def test_multiple_jobs(child):
    proc = child({"jobs": [{"id": "a"}, {"id": "b"}]}, {"status": "completed", "url": URL}, {"status": "pending"})
    pending = generate("t2i", "p", backend="higgsfield", timeout=0)
    assert pending.job_id == "t2i:b" and pending.urls == (URL,) and proc.call_count == 3
    assert pending.files[0].read_bytes() == PNG
    resumed = child({"status": "failed"})
    with pytest.raises(BackendError, match="t2i:b"):
        query("higgsfield", pending.job_id)
    resumed.assert_called_once()
    assert resumed.call_args.args[0][-1] == "b"


def test_explicit_jobs_win_over_media_ids_and_are_unique(child):
    child({"id": "media", "jobs": [{"job_id": "real"}, {"job_id": "real"}]})
    assert generate("t2i", "p", backend="higgsfield", wait=False).job_id == "t2i:real"
    proc = child({"status": "completed", "url": URL})
    assert query("higgsfield", "t2i:real,real").urls == (URL,)
    proc.assert_called_once()


def test_malformed_structured_answer_retains_evidence(child):
    proc = child({"structuredContent": ["abc"]})
    with pytest.raises(BackendError, match="abc"):
        generate("t2i", "p", backend="higgsfield", wait=False)
    proc.assert_called_once()


def test_aspect_ratio_is_not_rounded_to_pixels(child):
    preview = generate("t2i", "p", backend="higgsfield", dry_run=True, dim="3:2")
    assert json.loads(preview.raw["payload"][-1])["aspect_ratio"] == "3:2"


def test_magnific_batch_one_status_check(child):
    proc = child(
        {
            "allTerminal": True,
            "results": [
                {"status": "completed", "results": {"url": URL}},
                {"status": "completed", "results": {"url": URL + "?second"}},
            ],
        }
    )
    result = query("magnific", "t2i:one,two")
    assert result.urls == (URL, URL + "?second")
    proc.assert_called_once()
    assert proc.call_args.args[0][-3] == '["one", "two"]'
