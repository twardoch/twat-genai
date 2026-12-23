# this_file: src/twat_genai/backends/local.py
"""Map local image requests to isolated PEP 723 scripts shipped in the wheel."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from platformdirs import user_data_dir

from twat_genai.backends._output import output_path, save_media, validate_output
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult, Operation, Route, RunnerError
from twat_genai.runners import qwen_gguf
from twat_genai.runners._common import OFFLINE, _boolean, parse_dim

RUNNERS = Path(__file__).parents[1] / "runners"
EDITORS = {"bonsai-gguf", "bonsai-mlx", "qwen-gguf", "qwen-mlx", "qwen-funacc"}
GENERATORS = EDITORS | {"anima-gguf", "infinity-gguf", "lens-mlx", "supra-onnx", "zimage-ios"}
ALL = GENERATORS | {"mindview", "qwen-pe"}
_BONSAI_MODELS = {
    "bonsai-gguf": ("bonsai-flux2-klein-q2_k", "tokforge-bonsai-tq2"),
    "bonsai-mlx": ("bonsai-image-ternary", "bonsai-image-binary"),
}
_SIZE = {"width": int, "height": int, "seed": int}
_IMAGE = {**_SIZE, "steps": int}
_BONSAI = {**_IMAGE, "dim": str, "file-prompt": str, "llm": str, "verbose": _boolean}
_SD = {"cfg-scale": float, "vae": str, "sd-cli": str}
_OPTIONS: dict[str, dict[str, Callable[[str], Any]]] = {
    "anima-gguf": {**_IMAGE, "server": str, "timeout": int},
    "bonsai-gguf": {**_BONSAI, **_SD, "threads": int, "timeout": float, "offload-to-cpu": _boolean},
    "bonsai-mlx": {**_BONSAI, "model-path": str, "low-ram": _boolean, "enhance": _boolean},
    "infinity-gguf": {"pn": str, "seed": int, "cfg-scale": float, "tau": float},
    "lens-mlx": {**_IMAGE, "quantize": int},
    "qwen-funacc": {**_SIZE, "device": str},
    "qwen-gguf": {
        **_SD,
        "dim": qwen_gguf.dimensions,
        "steps": int,
        "lora": str,
        "lora-strength": float,
        "seed": int,
        "llm": str,
        "llm-vision": str,
        "enhance": _boolean,
    },
    "qwen-mlx": {**_IMAGE, "strength": float, "low-ram": _boolean, "enhance": _boolean},
    "supra-onnx": {"steps": int, "cfg": float, "seed": int, "provider": str},
    "zimage-ios": {**_IMAGE, "sd-cli": str},
}
_CHOICES = {
    "device": ("mps", "cuda", "cpu"),
    "pn": ("0.06M", "0.25M", "1M"),
    "quantize": (3, 4, 5, 6, 8),
    "lora": qwen_gguf.ADAPTERS,
}


def model_root() -> Path:
    """Resolve once before a runtime changes its working directory."""
    root = os.getenv("TWAT_GENAI_MODELS") or os.getenv("LMSTUDIO_MODELS")
    return Path(root).expanduser().absolute() if root else Path(user_data_dir("twat")) / "models"


def _command(runner: str, args: Sequence[str]) -> list[str]:
    if runner not in ALL:
        msg = f"Unknown local runner {runner!r}. Choose from {', '.join(sorted(ALL))}"
        raise BackendError(msg)
    script = RUNNERS / (runner.replace("-", "_") + ".py")
    return ["uv", "run", "--script", str(script), *args]


def _run(command: list[str], *, capture: bool, final: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ | {"TWAT_GENAI_MODELS": str(model_root())}
    env.pop("TWAT_GENAI_OUTPUT", None)
    if final is not None:
        env["TWAT_GENAI_OUTPUT"] = str(final.absolute())
    if command[4] in ("t2i", "i2i", "serve", "enhance"):
        env.update(OFFLINE)
    try:
        return subprocess.run(command, env=env, capture_output=capture, text=True, check=False)  # noqa: S603
    except OSError as exc:
        msg = f"Cannot launch uv: {exc}"
        raise BackendError(msg) from exc


def run_local(runner: str, args: Sequence[str]) -> int:
    """Forward runner actions and leave stdout and stderr attached."""
    if not args:
        msg = "Specify a runner action, e.g. models or download"
        raise BackendError(msg)
    return _run(_command(runner, args), capture=False).returncode


def _arguments(request: MediaRequest, runner: str, variant: str) -> list[str]:
    args = [request.operation, f"--prompt={request.prompt}"]
    if request.operation == "i2i":
        if len(request.images) != 1 or not Path(request.images[0]).expanduser().is_file():
            msg = "Local i2i needs exactly one local image file"
            raise BackendError(msg)
        args.append(f"--image={Path(request.images[0]).expanduser()}")
    elif request.images:
        msg = "Use i2i with a local input image"
        raise BackendError(msg)
    options = _OPTIONS[runner]
    if request.operation == "i2i" and runner in _BONSAI_MODELS:
        options = {**options, "strength": float}
    params: dict[str, Any] = {}
    if variant:
        args.append(f"--model={variant}")
    for key, value in request.params.items():
        name = key.replace("_", "-")
        if name not in options or not isinstance(value, str | int | float | Path):
            msg = f"Invalid {runner} option: {key}"
            raise BackendError(msg)
        text = str(value).lower() if isinstance(value, bool) else str(value)
        try:
            params[name] = options[name](text)
        except (ValueError, OverflowError, argparse.ArgumentTypeError) as exc:
            msg = f"Invalid {runner} option {key}: {exc}"
            raise BackendError(msg) from exc
        if (
            (name in _CHOICES and params[name] not in _CHOICES[name])
            or (name in {"steps", "cfg", "timeout", "lora-strength"} and params[name] <= 0)
            or (name == "server" and not text.startswith(("http://", "https://")))
        ):
            msg = f"Invalid {runner} option {key}: {text}"
            raise BackendError(msg)
        args.append(f"--{name}={text}")
    try:
        if runner == "qwen-gguf":
            if variant:
                qwen_gguf.model_file(variant)
            qwen_gguf.sampling(variant, params.get("lora"), params.get("steps"), params.get("cfg-scale"))
        elif runner in _BONSAI_MODELS:
            parse_dim(params.get("dim"), 1024, 1024)
    except (ValueError, OverflowError) as exc:
        raise BackendError(str(exc)) from exc
    return args


class LocalBackend(Backend):
    """Use a runner ID as the model, with an optional :variant suffix."""

    name = "local"
    route: ClassVar[Route] = "local"
    operations: ClassVar[frozenset[Operation]] = frozenset({"t2i", "i2i"})

    def models(self) -> list[dict[str, Any]]:
        return [
            {"id": name, "operations": ["t2i", "i2i"] if name in EDITORS else ["t2i"]} for name in sorted(GENERATORS)
        ]

    def generate(self, request: MediaRequest) -> MediaResult:
        runner, sep, variant = (request.model or "qwen-gguf").partition(":")
        if runner not in (EDITORS if request.operation == "i2i" else GENERATORS) or (
            sep and (not variant or (runner != "qwen-gguf" and variant not in _BONSAI_MODELS.get(runner, ())))
        ):
            msg = f"Unsupported local model for {request.operation}: {request.model}"
            raise BackendError(msg)
        validate_output(request)
        cmd = _command(runner, _arguments(request, runner, variant))
        target = output_path(request, ".png")
        if request.dry_run:
            return self.dry_run_result(request, runner, [*cmd, f"--output={target}"])
        with TemporaryDirectory() as folder:
            stage = Path(folder) / "image.png"
            result = _run([*cmd, f"--output={stage}"], capture=True, final=target if request.overwrite else None)
            if result.returncode:
                detail = (result.stderr or result.stdout or "").strip()
                if "offline" in detail.lower() and "twat-genai local" not in detail:
                    download = ["twat-genai", "local", runner, "download"]
                    if variant:
                        download.extend(["--model", variant])
                    if runner == "qwen-gguf" and request.params.get("lora"):
                        download.extend(["--lora", str(request.params["lora"])])
                    detail += f"\nRun {shlex.join(download)}"
                msg = f"{runner} exited with status {result.returncode}: {detail}"
                raise RunnerError(msg, result.returncode)
            files, _ = save_media([stage], request)
        return MediaResult(self.name, request.operation, files=files)
