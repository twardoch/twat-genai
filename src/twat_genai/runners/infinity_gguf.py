#!/usr/bin/env -S uv run -s
# /// script
# dependencies = ["huggingface_hub"]
# requires-python = ">=3.12"
# ///
# this_file: src/twat_genai/runners/infinity_gguf.py
"""Run the unofficial Infinity-2B GGUF release with its patched upstream code."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from _common import (
    ROOT,
    add_bool,
    checkout,
    download_files,
    install,
    model_status,
    require_weights,
    run_cli,
    staged_output,
    venv_python,
)

REPO = "kzopp/Infinity-2B-GGUF_UNOFFICIAL"
FILES = (
    "infinity_2b_reg_Q8_0.gguf",
    "flan-t5-xl-encoder-Q8_0.gguf",
    "Infinity/infinity_vae_d32_reg.pth",
    "generate_image_2b_q8_gguf.py",
    "infinity_gguf_utils.py",
    "Infinity/infinity/models/basic.py",
    "Infinity/infinity/models/infinity.py",
)
WEIGHTS = tuple(ROOT / REPO / f for f in FILES)
UPSTREAM = ROOT / "_runtime/Infinity"
RUNTIME = ROOT / "_runtime/Infinity-GGUF"
PYTHON = venv_python(RUNTIME / ".venv")
UPSTREAM_SHA = "9f9fcd1de7ead377ddf1106db1249a35f3a59143"
PACKAGES = (
    "torch==2.14.0",
    "torchvision==0.29.0",
    "transformers==5.17.0",
    "gguf",
    "opencv-python",
    "timm==0.9.6",
    "easydict",
    "typed-argument-parser",
    "gputil",
    "omegaconf",
    "pandas",
    "pytz",
    "imageio",
    "sentencepiece",
    "protobuf",
    "pillow",
    "kornia",
    "einops",
)


def prepare() -> None:
    """Overlay the release's GGUF patches on a pinned full Infinity checkout."""
    source = ROOT / REPO
    require_weights(WEIGHTS, "infinity-gguf")
    checkout(UPSTREAM, "https://github.com/FoundationVision/Infinity.git", UPSTREAM_SHA)
    (RUNTIME / "Infinity").mkdir(parents=True, exist_ok=True)
    shutil.copytree(UPSTREAM / "infinity", RUNTIME / "Infinity/infinity", dirs_exist_ok=True)
    for file in FILES[3:]:
        target = RUNTIME / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / file, target)
    # The release patches try to assign a method to NumPy 2's immutable ndarray.
    utility = RUNTIME / "infinity_gguf_utils.py"
    content = utility.read_text()
    start = content.index("# Monkey patch for NumPy 2.0 compatibility")
    end = content.index("import torch", start)
    utility.write_text(content[:start] + content[end:])
    script = RUNTIME / "generate_image_2b_q8_gguf.py"
    content = script.read_text()
    start = content.index("    # Apply NumPy 2.0 compatibility patch if needed")
    end = content.index("    # Load GGUF state dict", start)
    script.write_text(content[:start] + content[end:])
    # FlashAttention is optional on macOS; the released model checked its __code__ unconditionally.
    model = RUNTIME / "Infinity/infinity/models/infinity.py"
    content = model.read_text()
    old = (
        "customized_kernel_installed = any('Infinity' in arg_name for arg_name in flash_attn_func.__code__.co_varnames)"
    )
    if old not in content:
        msg = "Infinity release changed its FlashAttention check; review the patch"
        raise RuntimeError(msg)
    model.write_text(
        content.replace(
            old,
            "customized_kernel_installed = flash_attn_func is not None and any('Infinity' in arg_name for arg_name in flash_attn_func.__code__.co_varnames)",
        )
    )
    install(PYTHON, *PACKAGES)
    print(RUNTIME)


def generate(args: argparse.Namespace, target: Path) -> None:
    """Execute the author's CLI with explicit local model paths."""
    script = RUNTIME / "generate_image_2b_q8_gguf.py"
    if not script.is_file() or not PYTHON.is_file():
        msg = "Prepared Infinity runtime or Python environment missing; run twat-genai local infinity-gguf prepare"
        raise FileNotFoundError(msg)
    command = [
        str(PYTHON),
        str(script),
        "--prompt",
        args.prompt,
        "--infinity-gguf",
        str(WEIGHTS[0]),
        "--t5-gguf",
        str(WEIGHTS[1]),
        "--vae-path",
        str(WEIGHTS[2]),
        "--output",
        str(target.resolve()),
        "--pn",
        args.pn,
        "--seed",
        str(args.seed),
        "--cfg-scale",
        str(args.cfg_scale),
        "--tau",
        str(args.tau),
    ]
    subprocess.run(command, cwd=RUNTIME, check=True)  # noqa: S603


def main() -> int:
    """Expose local weight status, downloads, source preparation and generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    sub.add_parser("prepare")
    cmd = sub.add_parser("t2i")
    cmd.add_argument("--prompt", required=True)
    cmd.add_argument("--output", required=True)
    add_bool(cmd, "overwrite")
    cmd.add_argument("--pn", choices=("0.06M", "0.25M", "1M"), default="0.25M")
    cmd.add_argument("--seed", type=int, default=42)
    cmd.add_argument("--cfg-scale", type=float, default=3.0)
    cmd.add_argument("--tau", type=float, default=0.5)
    args = parser.parse_args()
    if args.action == "models":
        model_status("infinity-2b-q8_0", WEIGHTS)
    elif args.action == "download":
        from huggingface_hub import hf_hub_download

        download_files(REPO, FILES, hf_hub_download)
    elif args.action == "prepare":
        prepare()
    else:
        require_weights(WEIGHTS, "infinity-gguf")
        with staged_output(args.output, args.overwrite, *WEIGHTS) as target:
            generate(args, target)
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
