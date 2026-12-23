#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub"]
# ///
# this_file: src/twat_genai/runners/zimage_ios.py
"""Generate images with the Z-Image-Turbo iOS GGUF bundle and sd-cli."""

from __future__ import annotations

import argparse
import shlex
import subprocess

from _common import (
    ROOT,
    add_bool,
    download_files,
    find_sd_cli,
    model_status,
    require_weights,
    run_cli,
    sd_command,
    staged_output,
)

REPO = "jc-builds/Z-Image-Turbo-iOS"
FILES = (
    "z-image-turbo-Q3_K_M.gguf",
    "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    "ae.safetensors",
)


def command(args: argparse.Namespace) -> list[str]:
    """Use the bundle's matched denoiser, Qwen encoder, and FLUX.1 VAE."""
    if min(args.width, args.height) < 32 or args.width % 32 or args.height % 32:
        msg = "Width and height must be positive multiples of 32"
        raise ValueError(msg)
    if not 1 <= args.steps <= 9:
        msg = "Use 1 to 9 steps for this Turbo checkpoint"
        raise ValueError(msg)
    files = tuple(ROOT / REPO / file for file in FILES)
    binary = find_sd_cli(args.sd_cli, dry_run=args.dry_run)
    return [
        *sd_command(binary, files, args.prompt, args.width, args.height, args.steps, 1.0),
        "--sampling-method",
        "euler",
        "--diffusion-fa",
        "-s",
        str(args.seed),
        "-o",
        str(args.output),
    ]


def main() -> int:
    """List, fetch, or render the mobile-oriented Z-Image bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    cmd = sub.add_parser("t2i")
    cmd.add_argument("--prompt", required=True)
    cmd.add_argument("--output", required=True)
    add_bool(cmd, "overwrite")
    cmd.add_argument("--width", type=int, default=1024)
    cmd.add_argument("--height", type=int, default=1024)
    cmd.add_argument("--steps", type=int, default=9)
    cmd.add_argument("--seed", type=int, default=42)
    cmd.add_argument("--sd-cli")
    add_bool(cmd, "dry-run")
    args = parser.parse_args()

    files = [ROOT / REPO / file for file in FILES]
    if args.action == "models":
        model_status("z-image-turbo-ios", files)
    elif args.action == "download":
        from huggingface_hub import hf_hub_download

        download_files(REPO, FILES, hf_hub_download)
    elif args.dry_run:
        print(shlex.join(command(args)))
    else:
        require_weights(files, "zimage-ios")
        output = args.output
        with staged_output(output, args.overwrite, *files, args.sd_cli) as stage:
            args.output = stage
            subprocess.run(command(args), check=True)  # noqa: S603
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
