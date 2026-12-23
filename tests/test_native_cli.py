# this_file: tests/test_native_cli.py
"""Exact native CLI commands. All subprocesses and result downloads stay offline."""

import json
import subprocess
from unittest.mock import Mock

import httpx
import pytest

from tests.conftest import PNG
from twat_genai import BackendError, MediaRequest
from twat_genai.backends import _mcp
from twat_genai.backends.kling import KlingBackend
from twat_genai.backends.pixverse import PixverseBackend
from twat_genai.backends.pollo_cli import PolloCLIBackend

URL = "https://media.test/result"
REF = "https://media.test/input"
OPS = ("t2i", "i2i", "t2v", "i2v")
MODES = ("text_to_image", "image_to_image", "text_to_video", "image_to_video")


@pytest.fixture
def child(monkeypatch, wire):
    mock = Mock()
    monkeypatch.setattr("twat_genai.backends._mcp._execute", mock)
    monkeypatch.setattr(_mcp.shutil, "which", lambda exe: exe)
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    return mock


def response(body, kling=False):
    data = {"ok": True, "body": body} if kling else body
    return subprocess.CompletedProcess([], 0, json.dumps(data), "")


def calls(child):
    return [c.args[0] for c in child.call_args_list]


@pytest.mark.parametrize("backend", [KlingBackend(), PolloCLIBackend(), PixverseBackend()])
@pytest.mark.parametrize("op", OPS)
def test_dry_runs_are_offline(backend, op, child):
    request = MediaRequest(op, "a", images=(REF,) if op.startswith("i") else (), dry_run=True)
    data = backend.generate(request).raw["payload"]
    assert data[0] == backend.exe and "a" in data
    assert (REF in data) == op.startswith("i")
    child.assert_not_called()


@pytest.mark.parametrize(("op", "tool"), list(zip(OPS, MODES, strict=True)))
def test_kling_live_model_aliases_and_query(child, op, tool):
    video = op.endswith("v")
    field = "resolution" if video else "img_resolution"
    model = {"model": "demo", "arguments": [{"name": k} for k in ("aspect_ratio", field, "image_count", "audio")]}
    group = {"defaultModel": "demo", "models": [model]}
    child.side_effect = [
        response({"availableModels": {tool: group}}, True),
        response({"generationId": "g"}, True),
        response({"status": "completed", "works": [{"url": URL}]}, True),
    ]
    refs = (REF,) if op.startswith("i") else ()
    params = {"audio": False, "dim": "640x320", "resolution": "hd", "count": 1}
    args = [
        "kling",
        tool,
        "--model",
        "demo",
        "--prompt",
        "a",
        "--audio",
        "false",
        "--aspect_ratio",
        "2:1",
        "--" + field,
        "hd",
        "--image_count",
        "1",
    ]
    if refs:
        args += ["--image", REF]
    if op == "i2v":
        params["tail_image"] = REF
        args += ["--tailImage", REF]
    result = KlingBackend().generate(MediaRequest(op, "a", images=refs, params=params))
    assert calls(child) == [
        ["kling", "who_am_i", "--quiet"],
        [*args, "--quiet"],
        ["kling", "query_tasks", "g", "--quiet"],
    ]
    assert result.urls == (URL,) and result.files[0].read_bytes() == PNG


def test_kling_clean_choice_resumes(child):
    child.side_effect = [
        response({"availableModels": {"image_to_image": [{"model": "kling-image-v3_0_omni"}]}}, True),
        response({"generation_id": "g"}, True),
        response({"status": "completed", "works": [{"url": "https://other.test/x", "urlWithoutWatermark": URL}]}, True),
    ]
    result = KlingBackend().generate(
        MediaRequest("i2i", "a", images=(REF,), params={"wait": False, "no_watermark": True})
    )
    assert KlingBackend().query(result.job_id).urls == (URL,)
    assert calls(child)[-1] == ["kling", "query_tasks", "g", "--quiet"]


@pytest.mark.parametrize(("op", "mode"), list(zip(OPS, MODES, strict=True)))
def test_pollo_checks_credit_and_exact_inputs(child, op, mode):
    kind = mode.split("_")[-1]
    model = "openai/gpt-image-2-5" if kind == "image" else "bytedance/seedance-2-5"
    mode = mode.replace("_to_", "2")
    fields = [{"name": "prompt"}, {"name": "images", "type": "array"}, {"name": "audio"}]
    child.side_effect = [
        response({"capabilities": [{"type": mode, "fields": fields}]}),
        response({"discountCost": 2}),
        response({"credit": {"availableCredits": 2}}),
        response({"taskId": "t"}),
        response({"generations": [{"status": "succeed", "url": URL}]}),
    ]
    refs = (REF, REF) if op.startswith("i") else ()
    result = PolloCLIBackend().generate(MediaRequest(op, "a", images=refs, params={"audio": False, "num_outputs": 1}))
    args = [
        model,
        "--type",
        kind,
        "--audio",
        "false",
        "--prompt",
        "a",
        *(["--images", REF] * len(refs)),
        "--numOutputs",
        "1",
    ]
    assert calls(child) == [
        ["pollo", "--json", *cmd]
        for cmd in [
            ["model", "get", model, "--type", mode],
            ["generate", "cost", *args],
            ["account", "status"],
            ["generate", "create", *args],
            ["generate", "get", "t"],
        ]
    ]
    assert result.urls == (URL,) and result.files[0].read_bytes() == PNG


@pytest.mark.parametrize(("cost", "available"), [("nan", 2), (3, 2), (-1, 2), (False, 2), (1, True)])
def test_pollo_expensive_or_invalid_quote_never_submits(child, cost, available):
    child.side_effect = [
        response({"capabilities": [{"type": "text2image", "fields": [{"name": "prompt"}]}]}),
        response({"discountCost": cost}),
        response({"credit": {"availableCredits": available}}),
    ]
    with pytest.raises(BackendError, match="credit"):
        PolloCLIBackend().generate(MediaRequest("t2i", "a"))
    assert not any("create" in c for c in calls(child))


@pytest.mark.parametrize("op", OPS)
def test_pixverse_capabilities_and_no_wait_submission(child, op):
    kind = "image" if op.endswith("i") else "video"
    ref = "images" if kind == "image" else "image"
    refs = (REF,) if op.startswith("i") else ()
    fields = {k: {"flag": f"--{k} VALUE"} for k in ["prompt", "audio", ref]}
    child.side_effect = [
        response({"capability": {"parameters": fields, "default_model": "demo"}}),
        response({"credits": {"total": 3}}),
        response({"task_id": 17}),
        response({"status": "completed", "data": [{kind + "_url": URL}]}),
    ]
    result = PixverseBackend().generate(MediaRequest(op, "a", images=refs, params={"audio": False}))
    args = calls(child)
    key = args[2][args[2].index("--idempotency-key") + 1]
    assert key and args == [
        ["pixverse", "--json", *cmd]
        for cmd in [
            ["capabilities", "create", kind],
            ["account", "info"],
            [
                "create",
                kind,
                "-m",
                "demo",
                *(["--" + ref, REF] if refs else []),
                "--no-audio",
                "--prompt",
                "a",
                "--idempotency-key",
                key,
                "--timeout",
                "600",
                "--no-wait",
            ],
            ["task", "status", "17", "--type", kind],
        ]
    ]
    assert result.urls == (URL,) and result.files[0].read_bytes() == PNG


@pytest.mark.parametrize("mode", ["transition", "extend", "upscale"])
def test_pixverse_specialist_modes(mode):
    op, refs, params = ("i2v", (REF, REF), {}) if mode == "transition" else ("t2v", (), {"video": REF})
    args = (
        PixverseBackend()
        .generate(MediaRequest(op, "a", images=refs, dry_run=True, params={"mode": mode, **params}))
        .raw["payload"]
    )
    assert args[2:4] == ["create", mode] and REF in args
    assert ("--prompt" in args) == (mode != "upscale")


def test_pixverse_out_of_credits(child):
    child.side_effect = [
        response({"capability": {"parameters": {"prompt": {"flag": "--prompt"}}}}),
        response({"credits": {"total": 0}}),
    ]
    with pytest.raises(BackendError, match="credit"):
        PixverseBackend().generate(MediaRequest("t2i", "a"))
    assert child.call_count == 2


def test_pixverse_asset_fallback_is_staged_and_preserves_input(child):
    from pathlib import Path

    def answer(args, **kwargs):
        if "status" in args:
            return response({"data": {"asset_id": "asset", "status": "completed"}})
        assert args[:-1] == ["pixverse", "--json", "asset", "download", "asset", "--type", "image", "--dest"]
        if child.call_count == 2:
            raise subprocess.TimeoutExpired(args, 1)
        (Path(args[-1]) / "asset.png").write_bytes(PNG)
        return subprocess.CompletedProcess(args, 0, "", "")

    child.side_effect = answer
    result = PixverseBackend().query("t2i:123")
    assert result.files[0].read_bytes() == PNG
    assert not Path(calls(child)[-1][-1]).exists()


@pytest.mark.parametrize(
    ("backend", "payload", "argv"),
    [
        (PixverseBackend(), {"capabilities": [{"models": ["demo"]}]}, ["pixverse", "--json", "capabilities", "create"]),
        (PolloCLIBackend(), {"models": [{"brand": "brand", "alias": "demo"}]}, ["pollo", "--json", "model", "list"]),
        (KlingBackend(), {"availableModels": {"text_to_image": [{"model": "demo"}]}}, ["kling", "who_am_i", "--quiet"]),
    ],
)
def test_native_discovery_returns_ids(child, backend, payload, argv):
    child.return_value = response(payload, backend.name == "kling")
    rows = backend.models()
    assert rows and rows[0]["id"].endswith("demo")
    assert calls(child) == [argv]


@pytest.mark.parametrize(
    ("backend", "payload"),
    [
        (KlingBackend(), {"availableModels": {"text_to_image": {"models": [{"model": "demo"}]}}}),
        (PolloCLIBackend(), {"capabilities": [{"type": "text2image", "fields": [{"name": "prompt"}]}]}),
        (PixverseBackend(), {"capability": {"parameters": {"prompt": {"flag": "--prompt"}}}}),
    ],
)
def test_unknown_native_fields_stop_before_credit_or_upload(child, backend, payload):
    child.return_value = response(payload, backend.name == "kling")
    with pytest.raises(BackendError, match="mistake"):
        backend.generate(MediaRequest("t2i", "a", model="demo", params={"mistake": 1}))
    child.assert_called_once()


def test_pixverse_running_task_does_not_download_an_asset(child):
    child.return_value = response({"status": "running", "data": {"id": "placeholder"}})
    result = PixverseBackend().query("i2i:existing")
    assert result.job_id == "i2i:existing" and not result.files
    child.assert_called_once()


def test_pollo_partial_results_do_not_hide_failed_generation(child):
    child.return_value = response({"generations": [{"status": "succeed", "url": URL}, {"status": "failed"}]})
    result = PolloCLIBackend().query("t2i:existing")
    assert "t2i:existing" in result.raw["failures"][0] and result.urls == (URL,)
    assert result.files[0].read_bytes() == PNG
    child.assert_called_once()
