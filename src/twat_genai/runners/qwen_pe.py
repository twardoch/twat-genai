#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx-vlm>=0.6.15", "huggingface_hub>=0.35"]
# ///
# this_file: src/twat_genai/runners/qwen_pe.py
"""Rewrite Qwen-Image-2.1 text or edit prompts with the optional PE MLX models."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

from _common import ROOT, model_status, require_weights, run_cli

REPOS = {
    "t2i": "prithivMLmods/Qwen-Image-2.1-PE-T2I-MLX",
    "i2i": "prithivMLmods/Qwen-Image-2.1-PE-I2I-MLX",
}
SYSTEM_REPOS = {
    "t2i": "Qwen/Qwen-Image-2.1-PE-T2I",
    "i2i": "Qwen/Qwen-Image-2.1-PE-I2I",
}


def local_model(mode: str) -> Path:
    """Return the 4-bit checkpoint, which is the smallest published MLX variant."""
    return ROOT / REPOS[mode] / "4bit"


def model_files(mode: str) -> list[Path]:
    """Check both 4-bit shards, their index and the upstream system prompt."""
    path = local_model(mode)
    files = [
        path / "model.safetensors.index.json",
        ROOT / SYSTEM_REPOS[mode] / "system_prompt.txt",
    ]
    files += [path / f"model-{number:05d}-of-00002.safetensors" for number in (1, 2)]
    return files


def parse_rewrite(text: str, allow_plain: bool = True) -> dict[str, str]:
    """Extract the documented JSON answer after an optional reasoning block."""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if (
            isinstance(value, dict)
            and isinstance(value.get("rewritten_prompt"), str)
            and value["rewritten_prompt"].strip()
        ):
            return value
    # The 4-bit checkpoints also return a plain rewritten prompt in practice.
    plain = text.rsplit("</think>", 1)[-1].strip()
    if allow_plain and plain and "<think>" not in plain and not plain.startswith("{"):
        return {"rewritten_prompt": plain}
    msg = "Prompt enhancer returned no rewritten prompt"
    raise ValueError(msg)


def rewrite(mode: str, prompt: str, image: str | None = None) -> dict[str, str]:
    """Call the model card's documented mlx-vlm load and generation API."""
    path = local_model(mode)
    require_weights(model_files(mode), "qwen-pe", "--mode", mode)
    if (mode == "i2i" or image) and (not image or not Path(image).is_file()):
        msg = f"Input image not found: {image}"
        raise FileNotFoundError(msg)
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    system_prompt = (ROOT / SYSTEM_REPOS[mode] / "system_prompt.txt").read_text()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    model, processor = load(str(path))
    config = load_config(str(path))
    formatted = (
        apply_chat_template(processor, config, messages, num_images=1)
        if image
        else apply_chat_template(processor, config, messages)
    )
    kwargs = {"max_tokens": 1024, "temperature": 0.2}
    with contextlib.redirect_stdout(sys.stderr):
        output = (
            generate(model, processor, formatted, image=[image], **kwargs)
            if image
            else generate(model, processor, formatted, **kwargs)
        )
    return parse_rewrite(output.text, allow_plain=mode == "t2i")


def main() -> int:
    """Expose local model status, explicit download, and JSON prompt rewriting."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models")
    fetch = sub.add_parser("download")
    fetch.add_argument("--mode", choices=REPOS, default="t2i")
    for mode in REPOS:
        command = sub.add_parser(mode)
        command.add_argument("--prompt", required=True)
        command.add_argument("--image", required=mode == "i2i")
    args = parser.parse_args()
    if args.command == "models":
        for mode in REPOS:
            model_status(f"pe-{mode}-4bit", model_files(mode))
        return 0
    if args.command == "download":
        from huggingface_hub import hf_hub_download, snapshot_download

        print(
            snapshot_download(
                repo_id=REPOS[args.mode],
                allow_patterns=["4bit/*"],
                local_dir=ROOT / REPOS[args.mode],
            )
        )
        print(
            hf_hub_download(
                repo_id=SYSTEM_REPOS[args.mode],
                filename="system_prompt.txt",
                local_dir=ROOT / SYSTEM_REPOS[args.mode],
            )
        )
        return 0
    print(json.dumps(rewrite(args.command, args.prompt, args.image), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
