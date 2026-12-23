#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=0.35", "mflux==0.20.0"]
# ///
# this_file: src/twat_genai/runners/qwen_mlx.py
"""Generate Qwen-Image-2.1 images with JoyFusionAI MLX weights and MFLUX."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from _common import (
    ROOT,
    add_bool,
    default_output,
    enhance_prompt,
    enhancer_weights,
    model_status,
    require_weights,
    run_cli,
    staged_output,
)

REPO = "JoyFusionAI/Qwen-Image-2.1-MLX-4bit"


def model_dir() -> Path:
    """Keep the checkpoint in its Hugging Face owner/repository directory."""
    return ROOT / REPO


def model_files() -> list[Path]:
    """Require every published weight shard before claiming local readiness."""
    path = model_dir()
    weights = [path / "transformer" / f"{n}.safetensors" for n in range(2)]
    weights += [path / "text_encoder" / f"{n}.safetensors" for n in range(8)]
    weights.append(path / "vae" / "0.safetensors")
    return weights


def suggested_dimensions(ratio: str) -> tuple[int, int]:
    """Keep the default image area while honoring a PE aspect suggestion."""
    parts = ratio.split(":")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        msg = f"Invalid PE aspect ratio: {ratio!r}"
        raise ValueError(msg)
    x, y = map(int, parts)
    if min(x, y) < 1:
        msg = f"Invalid PE aspect ratio: {ratio!r}"
        raise ValueError(msg)
    width = max(16, round(768 * (x / y) ** 0.5 / 16) * 16)
    height = max(16, round(768 * (y / x) ** 0.5 / 16) * 16)
    return width, height


def build_command(args: argparse.Namespace, output: Path | None = None) -> list[str]:
    """Translate this small CLI to MFLUX's Qwen 2.1 command."""
    model = model_dir()
    if args.width % 16 or args.height % 16 or min(args.width, args.height) < 16:
        msg = "Width and height must be positive multiples of 16"
        raise ValueError(msg)
    if args.steps < 1 or not 0 <= args.strength <= 1:
        msg = "Steps must be positive and image strength must be between 0 and 1"
        raise ValueError(msg)
    cmd = [
        "mflux-generate-qwen-2.1",
        "--model",
        str(model),
        "--base-model",
        "qwen-image-2.1",
        "--prompt",
        args.prompt,
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--output",
        str(output or args.output),
    ]
    if args.low_ram:
        cmd.append("--low-ram")
    if args.image:
        image = Path(args.image)
        if not args.dry_run and not image.is_file():
            msg = f"Input image not found: {image}"
            raise FileNotFoundError(msg)
        cmd += ["--image", str(image), str(args.strength)]
    return cmd


def main() -> int:
    """Expose model listing, explicit download, t2i and i2i."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    for mode in ("t2i", "i2i"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--prompt", required=True)
        cmd.add_argument("--image", required=mode == "i2i")
        cmd.add_argument("--output")
        cmd.add_argument("--width", type=int, default=768)
        cmd.add_argument("--height", type=int, default=768)
        cmd.add_argument("--steps", type=int, default=40)
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--strength", type=float, default=0.75)
        add_bool(cmd, "low-ram", default=True)
        add_bool(cmd, "dry-run")
        add_bool(cmd, "enhance")
        add_bool(cmd, "overwrite")
    args = parser.parse_args()
    if args.command == "models":
        model_status("joy-4bit", model_files())
        return 0
    if args.command == "download":
        from huggingface_hub import snapshot_download

        print(snapshot_download(repo_id=REPO, local_dir=model_dir()))
        return 0
    weights = model_files()
    if not args.dry_run:
        require_weights(weights, "qwen-mlx")
    args.output = args.output or default_output(args.prompt, "qwen21-joy-4bit-")
    if args.dry_run:
        print(shlex.join(build_command(args)))
        return 0
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(ROOT / "_hf_cache"))
    with staged_output(args.output, args.overwrite, args.image, *weights, *enhancer_weights(args)) as temp:
        if args.enhance:
            result = enhance_prompt(args)
            args.prompt = result["rewritten_prompt"]
            if args.width == args.height == 768 and result.get("wh_ratio"):
                args.width, args.height = suggested_dimensions(result["wh_ratio"])
        subprocess.run(build_command(args, temp), check=True, env=env)  # noqa: S603 - pinned MFLUX argv
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
