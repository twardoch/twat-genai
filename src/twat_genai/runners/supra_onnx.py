#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["onnxruntime>=1.22", "transformers>=4.51", "numpy", "pillow", "huggingface_hub>=0.35"]
# ///
# this_file: src/twat_genai/runners/supra_onnx.py
"""Generate 256-pixel images with the Supra2 ONNX pipeline on CPU."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

from _common import (
    ROOT,
    add_bool,
    download_files,
    model_status,
    require_weights,
    run_cli,
    staged_output,
)

REPO = "Bartholomheow/Supra2-IMG-ONNX"
FILES = (
    "pipeline_config.json",
    "dit/model.onnx",
    "text_encoder/encoder_model.onnx",
    "vae_decoder/model.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spiece.model",
)


def gaussian(seed: int, count: int) -> Any:
    """Match the model author's Mulberry32 and Box-Muller seeded latent noise."""
    import numpy as np

    state = seed & 0xFFFFFFFF
    result = np.empty(count, dtype=np.float32)

    def rand() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        value = (state ^ (state >> 15)) * (1 | state) & 0xFFFFFFFF
        value = (value + ((value ^ (value >> 7)) * (61 | value) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((value ^ (value >> 14)) & 0xFFFFFFFF) / 4294967296

    for index in range(0, count, 2):
        radius = math.sqrt(-2 * math.log(max(rand(), 1e-12)))
        angle = 2 * math.pi * rand()
        result[index] = radius * math.cos(angle)
        if index + 1 < count:
            result[index + 1] = radius * math.sin(angle)
    return result


def generate(args: argparse.Namespace) -> None:
    """Run the release's Euler CFG recipe with local ONNX and tokenizer files."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    from transformers import AutoTokenizer

    local = ROOT / REPO
    cfg = json.loads((local / "pipeline_config.json").read_text())
    providers = [args.provider]
    dit = ort.InferenceSession(str(local / cfg["dit"]), providers=providers)
    encoder = ort.InferenceSession(str(local / cfg["text_encoder"]), providers=providers)
    vae = ort.InferenceSession(str(local / cfg["vae_decoder"]), providers=providers)
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    latent_type = np.float16 if cfg["dit_dtype"] != "fp32" else np.float32

    def encode(text: str) -> tuple[Any, Any]:
        tokens = tokenizer(
            [text],
            padding="max_length",
            truncation=True,
            max_length=cfg["ctx_len"],
            return_tensors="np",
        )
        ids = tokens["input_ids"].astype(np.int64)
        mask = tokens["attention_mask"].astype(np.int64)
        return encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0], (mask > 0).astype(np.float32)

    context, mask = encode(args.prompt)
    empty_context, empty_mask = encode("")
    size = cfg["latent_size"]
    count = cfg["latent_ch"] * size * size
    latent = gaussian(sum(map(ord, args.prompt)) + args.seed, count).reshape(1, cfg["latent_ch"], size, size)
    delta = 1.0 / args.steps
    for step in range(args.steps):
        time = np.array([step * delta], dtype=np.float32)
        velocities = [
            dit.run(
                None,
                {
                    "z": latent.astype(latent_type),
                    "t": time,
                    "ctx": ctx.astype(latent_type),
                    "ctx_mask": attn,
                },
            )[0].astype(np.float32)
            for ctx, attn in ((context, mask), (empty_context, empty_mask))
        ]
        latent += delta * (velocities[1] + args.cfg * (velocities[0] - velocities[1]))
        print(f"{step + 1}/{args.steps}", file=sys.stderr, flush=True)
    image = vae.run(None, {"z": (latent / cfg["vae_scale"]).astype(np.float32)})[0]
    rgb = (np.clip((image + 1) / 2, 0, 1) * 255).round().astype(np.uint8)[0].transpose(1, 2, 0)
    Image.fromarray(rgb).save(args.output)


def main() -> int:
    """List, download, or run the standalone ONNX pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    cmd = sub.add_parser("t2i")
    cmd.add_argument("--prompt", required=True)
    cmd.add_argument("--output", required=True)
    add_bool(cmd, "overwrite")
    cmd.add_argument("--steps", type=int, default=50)
    cmd.add_argument("--cfg", type=float, default=3.0)
    cmd.add_argument("--seed", type=int, default=0)
    cmd.add_argument("--provider", default="CPUExecutionProvider")
    args = parser.parse_args()

    files = [ROOT / REPO / file for file in FILES]
    if args.action == "models":
        model_status("supra2-onnx", files)
    elif args.action == "download":
        from huggingface_hub import hf_hub_download

        download_files(REPO, FILES, hf_hub_download)
    else:
        require_weights(files, "supra-onnx")
        if args.steps < 1 or args.cfg <= 0:
            msg = "Steps and CFG must be positive"
            raise ValueError(msg)
        output = args.output
        with staged_output(output, args.overwrite, *files) as stage:
            args.output = stage
            generate(args)
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
