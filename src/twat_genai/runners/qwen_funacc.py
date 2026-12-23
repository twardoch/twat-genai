#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub"]
# ///
# this_file: src/twat_genai/runners/qwen_funacc.py
"""Run the official Qwen-Image-2.1 Fun-Acc PDD adapter with Diffusers."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from _common import ROOT, add_bool, install, model_status, require_weights, run_cli, staged_output, venv_python

REPO = "alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs"
REVISION = "f7545234760e1847cd8e89e52bd951cb0b7e327f"
BASE = "Qwen/Qwen-Image-2.1"
RUNTIME_PYTHON = venv_python(ROOT / "_runtime/qwen21-funacc")
WEIGHT = "models/Qwen-Image-2.1-Fun-Acc-4Step.safetensors"
GLUE = ("qwenimage21_pdd.py", "lora_utils_pdd.py", "models/pdd_config.json")
BASE_WEIGHTS = (
    *(f"text_encoder/model-{index:05d}-of-00004.safetensors" for index in range(1, 5)),
    *(f"transformer/diffusion_pytorch_model-{index:05d}-of-00002.safetensors" for index in range(1, 3)),
    "vae/diffusion_pytorch_model.safetensors",
)


def model_files() -> tuple[Path, ...]:
    """List the adapter, runtime glue, templates and 33 GB of base weights."""
    return (
        ROOT / REPO / WEIGHT,
        *(ROOT / REPO / f for f in GLUE),
        ROOT / BASE / "model_index.json",
        ROOT / BASE / "processor/chat_template.jinja",
        *(ROOT / BASE / f for f in BASE_WEIGHTS),
    )


def download() -> None:
    """Fetch the release's pinned adapter/glue and the official base checkpoint."""
    from huggingface_hub import hf_hub_download, snapshot_download

    for name in (WEIGHT, *GLUE):
        print(
            hf_hub_download(REPO, name, revision=REVISION, local_dir=ROOT / REPO),
            flush=True,
        )
    print(
        snapshot_download(
            BASE,
            local_dir=ROOT / BASE,
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "*.jinja"],
        ),
        flush=True,
    )


def prepare() -> None:
    """Install the pinned Diffusers and PyTorch stack for the custom PDD code."""
    install(
        RUNTIME_PYTHON,
        "torch==2.14.0",
        "torchvision==0.29.0",
        "transformers==5.17.0",
        "accelerate",
        "peft",
        "safetensors",
        "pillow",
        "sentencepiece",
        "git+https://github.com/huggingface/diffusers.git@6256aa7666cedd47443adc8f82da9a10e110b09c",
    )


def generate(args: argparse.Namespace, output: Path) -> None:
    """Use the release's parallel decoder and its four-step callback unchanged."""
    base = ROOT / BASE
    import torch
    from diffusers import QwenImage21Pipeline
    from PIL import Image

    sys.path.insert(0, str(ROOT / REPO))
    from qwenimage21_pdd import (
        QwenImage21PDDScheduler,
        load_pdd_lora,
        pdd_step_callback,
    )

    pipe = QwenImage21Pipeline.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    config = load_pdd_lora(pipe.transformer, str(ROOT / REPO / WEIGHT))
    pipe.transformer.eval()
    pipe.scheduler = QwenImage21PDDScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.register_to_config(**config)
    sigmas = torch.tensor(config["pdd_sigmas"], dtype=torch.float32)
    if args.device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(args.device)
    options = {
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "num_inference_steps": 4,
        "true_cfg_scale": 1.0,
        "use_kv_cache": False,
        "generator": torch.Generator("cpu").manual_seed(args.seed),
        "callback_on_step_end": pdd_step_callback(pipe.transformer, sigmas, config["pdd_block_size"]),
    }
    if args.image:
        options["image"] = Image.open(args.image).convert("RGB")
    with torch.inference_mode():
        image = pipe(**options).images[0]
    image.save(output)


def main() -> int:
    """Expose download, status, text generation and editing commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    sub.add_parser("prepare")
    for command in ("t2i", "i2i"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--prompt", required=True)
        cmd.add_argument("--image", required=command == "i2i")
        cmd.add_argument("--output", required=True)
        add_bool(cmd, "overwrite")
        cmd.add_argument("--width", type=int, default=1024)
        cmd.add_argument("--height", type=int, default=1024)
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument(
            "--device", choices=("mps", "cuda", "cpu"), default="mps" if sys.platform == "darwin" else "cuda"
        )
    args = parser.parse_args()
    if args.command == "models":
        model_status("funacc-4", model_files())
    elif args.command == "download":
        download()
    elif args.command == "prepare":
        prepare()
    else:
        if min(args.width, args.height) < 32 or args.width % 32 or args.height % 32:
            msg = "Width and height must be positive multiples of 32"
            raise ValueError(msg)
        require_weights(model_files(), "qwen-funacc")
        if args.image and not Path(args.image).is_file():
            msg = f"Input image not found: {args.image}"
            raise FileNotFoundError(msg)
        if Path(sys.prefix).resolve() != RUNTIME_PYTHON.parent.parent.resolve():
            if not RUNTIME_PYTHON.is_file():
                msg = "Fun-Acc runtime missing; run twat-genai local qwen-funacc prepare"
                raise FileNotFoundError(msg)
            os.execv(str(RUNTIME_PYTHON), [str(RUNTIME_PYTHON), __file__, *sys.argv[1:]])  # noqa: S606 - prepared venv
        with staged_output(args.output, args.overwrite, args.image, *model_files()) as temp:
            generate(args, temp)
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
