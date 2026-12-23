# this_file: src/twat_genai/runners/_common.py
"""Standard-library helpers for scripts running outside the package environment."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def _data_dir() -> Path:
    """Standalone fallback. The launcher always supplies the platformdirs root."""
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support"
    if sys.platform == "win32":
        return Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local") / "twat"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")


ROOT = (
    Path(os.getenv("TWAT_GENAI_MODELS") or os.getenv("LMSTUDIO_MODELS") or _data_dir() / "twat/models")
    .expanduser()
    .absolute()
)
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "UV_OFFLINE": "1"}


def run_cli(main: Callable[[], int]) -> int:
    """Keep the original runtime status and report actionable failures on stderr."""
    if sys.argv[1:2] and sys.argv[1] in ("t2i", "i2i", "serve", "enhance"):
        os.environ.update(OFFLINE)
    try:
        return main()
    except KeyboardInterrupt:
        return 130
    except (OSError, KeyError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1


def _boolean(text: str) -> bool:
    if text.lower() not in ("true", "false"):
        msg = "expected true or false"
        raise argparse.ArgumentTypeError(msg)
    return text.lower() == "true"


def add_bool(parser: argparse.ArgumentParser, name: str, default: bool = False) -> None:
    flags = [f"--{name}"]
    if "-" in name:
        flags.append("--" + name.replace("-", "_"))
    parser.add_argument(*flags, nargs="?", const=True, default=default, type=_boolean)
    if default:
        parser.add_argument(f"--no-{name}", dest=name.replace("-", "_"), action="store_false")


def weights_ready(paths: Iterable[Path]) -> bool:
    return all(path.is_file() and path.stat().st_size for path in paths)


def require_weights(paths: Iterable[Path], runner: str, *download_args: str) -> None:
    # The backend stages its image separately, so check the final destination too.
    final = os.getenv("TWAT_GENAI_OUTPUT")
    for path in paths:
        if final and Path(final).is_file() and path.is_file() and os.path.samefile(final, path):
            msg = f"Output and input are the same file: {final}"
            raise ValueError(msg)
        if not weights_ready([path]):
            command = shlex.join(["twat-genai", "local", runner, "download", *download_args])
            msg = f"Missing or empty {path}. Run {command}"
            raise FileNotFoundError(msg)


def model_status(name: str, paths: Iterable[Path]) -> None:
    print(f"{name}\t{'ready' if weights_ready(paths) else 'missing'}")


def download_files(repo: str, files: Iterable[str], fetch: Callable[..., str]) -> None:
    for name in files:
        print(fetch(repo, name, local_dir=ROOT / repo), flush=True)


def checkout(path: Path, url: str, revision: str) -> None:
    """Install pinned upstream source once. Leave existing checkouts untouched."""
    if not (path / ".git").is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", url, str(path)], check=True)  # noqa: S603, S607
        subprocess.run(["git", "checkout", revision], cwd=path, check=True)  # noqa: S603, S607
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()  # noqa: S607
    if current != revision:
        msg = f"{path} is at {current}, expected {revision}"
        raise RuntimeError(msg)


def link_weight(source: Path, target: Path, *, relink: bool = False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if relink and target.is_symlink() and target.resolve() != source.resolve():
        target.unlink()
    if not target.exists():
        target.symlink_to(source.absolute())
    elif not target.samefile(source):
        msg = f"Unexpected model at {target}"
        raise FileExistsError(msg)


def find_sd_cli(explicit: str | None, *, dry_run: bool = False) -> str:
    binary = explicit or os.environ.get("SD_CLI")
    candidates = [binary] if binary else [str(ROOT / "_runtime/sd-cpp/sd-cli"), "sd-cli", "sd"]
    for candidate in candidates:
        if found := shutil.which(candidate):
            return found
        if binary and Path(candidate).is_file():
            return str(Path(candidate).absolute())
    if dry_run:
        return binary or "sd-cli"
    msg = "Cannot find stable-diffusion.cpp. Set --sd-cli or SD_CLI."
    raise FileNotFoundError(msg)


def sd_command(
    binary: str, weights: Sequence[Path], prompt: str, width: int, height: int, steps: int, cfg_scale: float
) -> list[str]:
    """Start an sd-cli command with the matched denoiser, encoder and VAE."""
    diffusion, encoder, vae = weights
    return [
        binary,
        "-M",
        "img_gen",
        "--diffusion-model",
        str(diffusion),
        "--llm",
        str(encoder),
        "--vae",
        str(vae),
        "-p",
        prompt,
        "-W",
        str(width),
        "-H",
        str(height),
        "--steps",
        str(steps),
        "--cfg-scale",
        str(cfg_scale),
    ]


@contextmanager
def staged_output(output: str | Path, overwrite: bool, *inputs: str | Path | None) -> Iterator[Path]:
    """Give external writers a fresh filename and publish only a complete image."""
    target = Path(output).expanduser().absolute()

    def check() -> None:
        if not target.exists() and not target.is_symlink():
            return
        if not target.is_file() or overwrite is not True:
            msg = f"Output exists: {target}"
            raise FileExistsError(msg)
        for source in inputs:
            if source and Path(source).is_file() and os.path.samefile(target, source):
                msg = f"Output and input are the same file: {target}"
                raise ValueError(msg)

    check()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".twat-genai-") as folder:
        stage = Path(folder) / target.name
        yield stage
        if stage.is_symlink() or not weights_ready([stage]):
            msg = f"No image written for {target}"
            raise RuntimeError(msg)
        check()
        if overwrite is True:
            stage.replace(target)
            return
        with target.open("xb") as handle:
            reserved = os.fstat(handle.fileno())
        try:
            stage.replace(target)
        except OSError:
            if target.exists() and os.path.samestat(reserved, target.lstat()):
                target.unlink()
            raise


def default_output(prompt: str, prefix: str = "") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:32] or "image"
    return f"{prefix}{slug}.png"


def enhancer_weights(args: argparse.Namespace) -> list[Path]:
    """Protect the same inputs the isolated Qwen PE script will read."""
    if not args.enhance:
        return []
    from qwen_pe import model_files

    weights = model_files(args.command)
    require_weights(weights, "qwen-pe", "--mode", args.command)
    return weights


def enhance_prompt(args: argparse.Namespace) -> dict[str, Any]:
    script = Path(__file__).with_name("qwen_pe.py")
    cmd = ["uv", "run", "--script", str(script), args.command, f"--prompt={args.prompt}"]
    if args.image:
        cmd.append(f"--image={args.image}")
    try:
        return json.loads(subprocess.check_output(cmd, text=True, env=os.environ | OFFLINE, stderr=subprocess.PIPE))  # noqa: S603
    except subprocess.CalledProcessError as exc:
        print(exc.stderr, file=sys.stderr)
        if "offline" in (exc.stderr or "").lower() and "twat-genai local" not in exc.stderr:
            print(f"Run twat-genai local qwen-pe download --mode {args.command}", file=sys.stderr)
        raise


def read_prompt(prompt: str | None, file_prompt: str | None) -> str:
    parts = [Path(file_prompt).read_text(encoding="utf-8").rstrip("\r\n")] if file_prompt else []
    if prompt:
        parts.append(prompt)
    text = "\n\n".join(parts).strip()
    if not text:
        msg = "Provide --prompt or --file-prompt"
        raise ValueError(msg)
    return text


def parse_dim(dim: str | None, default_w: int, default_h: int) -> tuple[int, int]:
    """Fit Bonsai aspect ratios to 1024 pixels and snap to the 16-pixel grid."""
    width, height = default_w, default_h
    if dim and ":" in dim:
        x, y = map(float, dim.split(":"))
        if min(x, y) <= 0:
            msg = "Aspect ratio must be positive"
            raise ValueError(msg)
        width, height = int(1024 * x / max(x, y)), int(1024 * y / max(x, y))
    elif dim:
        width, height = map(int, dim.lower().split("x"))
    return max(16, width // 16 * 16), max(16, height // 16 * 16)


def bonsai_options(cmd: argparse.ArgumentParser, models: Mapping[str, object], mode: str) -> None:
    cmd.add_argument("--prompt")
    cmd.add_argument("--file-prompt", "--file_prompt")
    cmd.add_argument("--model", choices=models, default=next(iter(models)))
    cmd.add_argument("--width", type=int, default=1024)
    cmd.add_argument("--height", type=int, default=1024)
    cmd.add_argument("--dim")
    cmd.add_argument("--steps", type=int)
    cmd.add_argument("--seed", type=int, default=-1)
    cmd.add_argument("--llm")
    cmd.add_argument("--output")
    add_bool(cmd, "overwrite")
    add_bool(cmd, "verbose")
    if mode == "i2i":
        cmd.add_argument("--image", required=True, type=Path)
        cmd.add_argument("--strength", type=float, default=0.85)
    else:
        cmd.set_defaults(image=None, strength=None)


def venv_python(folder: Path) -> Path:
    """Find the interpreter of a prepared environment on any system."""
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(python: Path, *packages: str) -> None:
    """Prepare a pinned Python runtime only on explicit request."""
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", "3.13", str(python.parent.parent)], check=True)  # noqa: S603, S607
    subprocess.run(["uv", "pip", "install", "--python", str(python), "--link-mode", "copy", *packages], check=True)  # noqa: S603, S607
