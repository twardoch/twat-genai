#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["fire", "rich", "loguru", "python-slugify", "pathvalidate", "huggingface_hub", "pillow"]
# ///
# this_file: src/twat_genai/runners/bonsai_gguf.py
"""Run the Bonsai FLUX.2 Klein GGUF bundles through stable-diffusion.cpp."""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any

from _common import (
    ROOT,
    add_bool,
    bonsai_options,
    default_output,
    find_sd_cli,
    parse_dim,
    read_prompt,
    require_weights,
    run_cli,
    sd_command,
    staged_output,
)

DEFAULT_MODEL = "bonsai-flux2-klein-q2_k"
TOKFORGE = "tokforge-bonsai-tq2"
TOKFORGE_REPO = "darkmaniac7/TokForge-Bonsai-Image-4B-GGUF"
MODELS: dict[str, dict[str, Any]] = {
    DEFAULT_MODEL: {
        "description": "Bonsai Image ternary 4B (FLUX.2 Klein), Q2_K GGUF via stable-diffusion.cpp",
        "files": (
            ("biali/bonsai-image-ternary-4B-FLUX2-klein-GGUF", "bonsai-flux2-klein-ternary-q2_k.gguf"),
            ("Mungert/Qwen3-4B-GGUF", "Qwen3-4B-iq2_xxs.gguf"),
            ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors"),
        ),
    },
    TOKFORGE: {
        "description": "TokForge Bonsai Image 4B ternary GGUF bundle",
        "files": (
            (TOKFORGE_REPO, "bonsai_klein_official_tq2g128.gguf"),
            (TOKFORGE_REPO, "Qwen3-4B-Q4_K_M.gguf"),
            (TOKFORGE_REPO, "flux2-vae.safetensors"),
        ),
    },
}


def list_models(style: str) -> None:
    if style == "json":
        entries = {}
        for name, info in MODELS.items():
            entry = {"description": info["description"]}
            for role, (repo, filename) in zip(("diffusion", "llm", "vae"), info["files"], strict=True):
                entry.update({role: str(ROOT / repo / filename), f"{role}_repo": repo, f"{role}_file": filename})
            entries[name] = entry
        print(json.dumps(entries, indent=2))
    else:
        for name, info in MODELS.items():
            repo, filename = info["files"][0]
            print(f"{name}\t{ROOT / repo / filename}\t{info['description']}" if style == "table" else name)


def render(args: argparse.Namespace, prompt: str, weights: list[Path], target: Path) -> None:
    width, height = parse_dim(args.dim, args.width, args.height)
    steps = args.steps if args.steps is not None else (2 if args.model == TOKFORGE else 8 if args.image else 4)
    if steps < 1 or args.timeout <= 0:
        msg = "Steps and timeout must be positive"
        raise ValueError(msg)
    cmd = [
        *sd_command(find_sd_cli(args.sd_cli), weights, prompt, width, height, steps, args.cfg_scale),
        "-s",
        str(args.seed),
        "--diffusion-fa",
        "--vae-tiling",
        "-o",
        str(target),
    ]
    if args.model == TOKFORGE:
        cmd += ["--guidance", "1", "--sampling-method", "euler", "--scheduler", "simple", "--flow-shift", "3"]
    if args.threads > 0:
        cmd += ["-t", str(args.threads)]
    if args.offload_to_cpu:
        cmd.append("--offload-to-cpu")
    if args.image is not None:
        cmd += ["-i", str(args.image), "--strength", str(args.strength)]
    if args.verbose:
        cmd.append("-v")
    try:
        subprocess.run(cmd, capture_output=not args.verbose, text=True, timeout=args.timeout, check=True)  # noqa: S603 - local sd-cli argv
    except subprocess.TimeoutExpired as exc:
        msg = f"sd-cli timed out after {args.timeout}s. Try increasing --timeout"
        raise RuntimeError(msg) from exc
    except subprocess.CalledProcessError as exc:
        print("\n".join((exc.stderr or exc.stdout or "").splitlines()[-15:]), file=sys.stderr)
        raise
    if args.model == TOKFORGE:
        from PIL import Image

        with Image.open(target) as rendered:
            if all(low == high for low, high in rendered.convert("RGB").getextrema()):
                msg = "TokForge produced a flat image on this backend. The bundle manifest demotes non-Adreno routes."
                raise RuntimeError(msg)


def generate(args: argparse.Namespace) -> None:
    prompt = read_prompt(args.prompt, args.file_prompt)
    weights = [ROOT / repo / name for repo, name in MODELS[args.model]["files"]]
    if args.llm:
        weights[1] = Path(args.llm).expanduser()
    if args.vae:
        weights[2] = Path(args.vae).expanduser()
    require_weights(weights, "bonsai-gguf", "--model", args.model)
    if args.image is not None and not args.image.is_file():
        msg = f"Input image not found: {args.image}"
        raise FileNotFoundError(msg)
    if args.seed < 0:
        args.seed = secrets.randbits(31)
    output = args.output or default_output(prompt)
    with staged_output(output, args.overwrite, args.image, args.file_prompt, *weights, args.sd_cli) as target:
        render(args, prompt, weights, target)
    print(f"Image saved: {output} (seed {args.seed})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models").add_argument("--format", choices=("simple", "table", "json"), default="simple")
    download = sub.add_parser("download")
    download.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    add_bool(download, "verbose")
    for mode in ("t2i", "i2i"):
        cmd = sub.add_parser(mode)
        bonsai_options(cmd, MODELS, mode)
        cmd.add_argument("--cfg-scale", "--cfg_scale", type=float, default=1.0)
        cmd.add_argument("--vae")
        cmd.add_argument("--sd-cli", "--sd_cli")
        cmd.add_argument("--threads", type=int, default=-1)
        cmd.add_argument("--timeout", type=float, default=1800.0)
        add_bool(cmd, "offload-to-cpu")
    args = parser.parse_args()
    if args.command == "models":
        list_models(args.format)
    elif args.command == "download":
        from huggingface_hub import hf_hub_download

        for repo, filename in MODELS[args.model]["files"]:
            print(hf_hub_download(repo_id=repo, filename=filename, local_dir=ROOT / repo))
    else:
        generate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
