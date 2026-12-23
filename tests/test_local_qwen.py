# this_file: tests/test_local_qwen.py
"""Exercise the Qwen runners as scripts without a model or runtime."""

from __future__ import annotations

import os
import runpy
import shlex
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

RUNNERS = Path(__file__).resolve().parents[1] / "src/twat_genai/runners"


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("TWAT_GENAI_MODELS", str(tmp_path))
    monkeypatch.syspath_prepend(str(RUNNERS))
    monkeypatch.delitem(sys.modules, "_common", raising=False)
    monkeypatch.delitem(sys.modules, "qwen_pe", raising=False)
    yield
    sys.modules.pop("qwen_pe", None)
    sys.modules.pop("_common", None)


def invoke(name: str, *args: str) -> int:
    path = RUNNERS / f"qwen_{name}.py"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", [str(path), *args])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(path), run_name="__main__")
    return exc.value.code


def test_qwen_gguf_when_accelerated_then_uses_fixed_schedule(capsys: pytest.CaptureFixture[str]) -> None:
    args = ("t2i", "--prompt", "a forest", "--dim", "4:1", "--lora", "pruna-5", "--dry-run")
    assert invoke("gguf", *args) == 0
    cmd = shlex.split(capsys.readouterr().out)
    assert cmd[cmd.index("-W") + 1 : cmd.index("--sampling-method")] == [
        "2048",
        "-H",
        "512",
        "--steps",
        "5",
        "--cfg-scale",
        "1.0",
    ]
    assert cmd[cmd.index("--sigmas") + 1] == "1,0.94,0.8571428571,0.6666666667,0.4,0"
    assert invoke("gguf", *args, "--steps=6") == 1
    assert "exactly 5 steps" in capsys.readouterr().err


def test_qwen_gguf_when_missing_lora_then_names_complete_download(capsys: pytest.CaptureFixture[str]) -> None:
    assert invoke("gguf", "t2i", "--prompt", "hi", "--model", "unsloth-q3_k_m", "--lora", "turbo8") == 1
    assert "twat-genai local qwen-gguf download --model unsloth-q3_k_m --lora turbo8" in capsys.readouterr().err


def test_qwen_mlx_when_preview_then_no_enhancer_or_child(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        invoke(
            "mlx",
            "i2i",
            "--prompt",
            "edit",
            "--image",
            "input picture.png",
            "--dry-run",
            "--enhance",
            "--low-ram=FALSE",
        )
        == 0
    )
    cmd = shlex.split(capsys.readouterr().out)
    assert "--low-ram" not in cmd
    assert cmd[-3:] == ["--image", "input picture.png", "0.75"]


def test_qwen_pe_when_rewriting_then_requires_json_for_edits(capsys: pytest.CaptureFixture[str]) -> None:
    assert invoke("pe", "i2i", "--image", "input.png", "--prompt", "edit") == 1
    assert "twat-genai local qwen-pe download --mode i2i" in capsys.readouterr().err
    parse = runpy.run_path(str(RUNNERS / "qwen_pe.py"))["parse_rewrite"]
    assert parse("<think>...</think> hello") == {"rewritten_prompt": "hello"}
    assert parse('{"rewritten_prompt": "hi"}', allow_plain=False) == {"rewritten_prompt": "hi"}
    with pytest.raises(ValueError, match="no rewritten prompt"):
        parse("hello", allow_plain=False)


def test_qwen_funacc_when_missing_then_no_runtime_handoff(capsys: pytest.CaptureFixture[str]) -> None:
    assert invoke("funacc", "t2i", "--prompt", "hello", "--output", "result.png", "--device=cpu") == 1
    assert "twat-genai local qwen-funacc download" in capsys.readouterr().err


def test_qwen_mlx_when_sdks_fail_then_keeps_original(monkeypatch: pytest.MonkeyPatch) -> None:
    for weight in runpy.run_path(str(RUNNERS / "qwen_mlx.py"))["model_files"]():
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"fixture")
    target = Path("kept.png")
    target.write_bytes(b"before")

    def fail(cmd: list[str], **kwargs: object) -> None:
        assert cmd[0] == "mflux-generate-qwen-2.1"
        assert "--low-ram" in cmd
        stage = Path(cmd[cmd.index("--output") + 1])
        assert stage != target.resolve()
        stage.write_bytes(b"partial")
        raise subprocess.CalledProcessError(13, cmd)

    monkeypatch.setattr(subprocess, "run", fail)
    assert invoke("mlx", "t2i", "--prompt=hello", "--output=kept.png", "--overwrite=TRUE") == 13
    assert target.read_bytes() == b"before"


def test_qwen_mlx_when_missing_then_no_enhancer(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=AssertionError("enhancer started")))
    assert invoke("mlx", "t2i", "--prompt=hi", "--enhance") == 1
    assert "twat-genai local qwen-mlx download" in capsys.readouterr().err


@pytest.mark.parametrize(("name", "mode"), [("mlx", "t2i"), ("gguf", "i2i")])
@pytest.mark.parametrize("target", ["direct", "final", "default"])
def test_qwen_when_output_aliases_enhancer_then_no_child(
    name: str,
    mode: str,
    target: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    png_file: str,
) -> None:
    from argparse import Namespace

    files = runpy.run_path(str(RUNNERS / f"qwen_{name}.py"))["model_files"]
    if name == "gguf":
        args = Namespace(
            model="uc-q4_k_m", dry_run=True, image=png_file, llm=None, vae=None, llm_vision=None, lora=None
        )
        weights = list(files(args).values())
    else:
        weights = files()
    pe = runpy.run_path(str(RUNNERS / "qwen_pe.py"))["model_files"](mode)
    for weight in [*weights, *pe]:
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"fixture")
    alias = Path("qwen21-joy-4bit-hi.png" if name == "mlx" else "qwen21-uc-q4_k_m-hi.png")
    alias.hardlink_to(pe[-1])
    if target == "final":
        monkeypatch.setenv("TWAT_GENAI_OUTPUT", str(alias))
    output = "stage.png" if target == "final" else alias
    options = [] if target == "default" else [f"--output={output}"]
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=AssertionError("enhancer started")))
    image = [f"--image={png_file}"] if mode == "i2i" else []
    assert invoke(name, mode, "--prompt=hi", "--enhance", "--overwrite", *options, *image) == 1
    assert "same file" in capsys.readouterr().err
    assert pe[-1].samefile(alias) and pe[-1].read_bytes() == b"fixture"
