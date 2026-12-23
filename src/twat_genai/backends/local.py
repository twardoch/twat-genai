# this_file: src/twat_genai/backends/local.py
"""Map local image requests to isolated PEP 723 scripts shipped in the wheel."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from platformdirs import user_data_dir

from twat_genai.backends._output import output_path, save_media, validate_output
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult, Operation, Route, RunnerError
from twat_genai.runners._common import OFFLINE

RUNNERS = Path(__file__).parents[1] / "runners"
EDITORS = {"bonsai-gguf", "bonsai-mlx", "qwen-gguf", "qwen-mlx", "qwen-funacc"}
GENERATORS = EDITORS | {"anima-gguf", "infinity-gguf", "lens-mlx", "supra-onnx", "zimage-ios"}
ALL = GENERATORS | {"mindview", "qwen-pe"}
VARIANTS = {"qwen-gguf", "bonsai-gguf", "bonsai-mlx"}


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
    if variant:
        args.append(f"--model={variant}")
    for key, value in request.params.items():
        name = key.replace("_", "-")
        if (
            not re.fullmatch("[a-z][a-z0-9-]*", name)
            or any(
                flag.startswith(name) for flag in ("prompt", "image", "output", "overwrite", "dry-run", "model", "help")
            )
            or not isinstance(value, str | int | float | Path)
        ):
            msg = f"Invalid {runner} option: {key}"
            raise BackendError(msg)
        args.append(f"--{name}={str(value).lower() if isinstance(value, bool) else value}")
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
            sep and (not variant or runner not in VARIANTS)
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
