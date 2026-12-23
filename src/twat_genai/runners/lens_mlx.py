#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["mflux==0.20.0", "huggingface_hub>=0.35"]
# ///
# this_file: src/twat_genai/runners/lens_mlx.py
"""Run Lens Turbo with MFLUX and the local GPT-OSS 20B MXFP4-Q8 encoder."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from _common import (
    ROOT,
    add_bool,
    default_output,
    model_status,
    require_weights,
    run_cli,
    staged_output,
)

LENS_REPO = "Comfy-Org/Lens"
LENS_FILE = "diffusion_models/lens_turbo_bf16.safetensors"
ENCODER_REPO = "mlx-community/gpt-oss-20b-MXFP4-Q8"
VAE_REPO = "black-forest-labs/FLUX.2-klein-4B"


def model_files() -> list[Path]:
    """Lens requires three encoder shards and a FLUX VAE."""
    files = [ROOT / LENS_REPO / LENS_FILE]
    files += [ROOT / ENCODER_REPO / f"model-{part:05d}-of-00003.safetensors" for part in (1, 2, 3)]
    vae = ROOT / VAE_REPO / "vae"
    return [*files, vae / "config.json", *(list(vae.glob("*.safetensors")) or [vae / "*.safetensors"])]


def validate(args: argparse.Namespace) -> None:
    """Reject dimensions and quantizations that Lens cannot run."""
    if min(args.width, args.height) < 16 or args.width % 16 or args.height % 16:
        msg = "Width and height must be positive multiples of 16"
        raise ValueError(msg)
    if args.steps < 1 or args.quantize not in (3, 4, 5, 6, 8):
        msg = "Steps must be positive; quantize must be 3, 4, 5, 6, or 8"
        raise ValueError(msg)


def generate(args: argparse.Namespace) -> None:
    """Load Lens from local repositories and render one image."""
    os.environ.setdefault("HF_HOME", str(ROOT / "_hf_cache"))
    from mflux.models.common.config import ModelConfig
    from mflux.models.lens.variants.txt2img.lens_image import LensImage

    denoiser, encoder = ROOT / LENS_REPO, ROOT / ENCODER_REPO
    model = LensImage(
        model_config=ModelConfig.lens_turbo(),
        quantize=args.quantize,
        model_path=str(denoiser),
        encoder_path=str(encoder),
    )
    image = model.generate_image(
        seed=args.seed,
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
    )
    image.save(path=str(args.output))


def main() -> int:
    """List, download or run the local Lens model components."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    run = sub.add_parser("t2i")
    run.add_argument("--prompt", required=True)
    run.add_argument("--output")
    run.add_argument("--width", type=int, default=512)
    run.add_argument("--height", type=int, default=512)
    run.add_argument("--steps", type=int, default=4)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--quantize", type=int, default=8)
    add_bool(run, "dry-run")
    add_bool(run, "overwrite")
    args = parser.parse_args()

    if args.command == "models":
        model_status("lens-turbo", model_files())
    elif args.command == "download":
        from huggingface_hub import snapshot_download

        for repo, patterns in (
            (LENS_REPO, [LENS_FILE]),
            (ENCODER_REPO, ["*.safetensors", "*.json", "tokenizer.json"]),
            (VAE_REPO, ["vae/*.safetensors", "vae/config.json"]),
        ):
            print(snapshot_download(repo_id=repo, allow_patterns=patterns, local_dir=ROOT / repo))
    else:
        validate(args)
        output = args.output or default_output(args.prompt, "lens-turbo-")
        if args.dry_run:
            print(
                f"LensImage(model_path={ROOT / LENS_REPO}, encoder_path={ROOT / ENCODER_REPO}, quantize={args.quantize}) -> {output}"
            )
            return 0
        files = model_files()
        require_weights(files, "lens-mlx")
        with staged_output(output, args.overwrite, *files) as stage:
            args.output = stage
            generate(args)
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
