#!/usr/bin/env -S uv run -s
# /// script
# dependencies = ["huggingface_hub"]
# requires-python = ">=3.12"
# ///
# this_file: src/twat_genai/runners/anima_gguf.py
"""Run Anima Turbo GGUF through the upstream ComfyUI and ComfyUI-GGUF nodes."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from _common import (
    ROOT,
    add_bool,
    checkout,
    download_files,
    install,
    link_weight,
    model_status,
    require_weights,
    run_cli,
    staged_output,
    venv_python,
)

REPO = "vanes430/Anima-Turbo-V1.1-GGUF"
FILES = (
    "anima-turbo-v1.1-Q4_K_M.gguf",
    "split_files/text_encoders/qwen_3_06b_base.safetensors",
    "split_files/vae/qwen_image_vae.safetensors",
)
WEIGHTS = tuple(ROOT / REPO / f for f in FILES)
COMFY = ROOT / "_runtime/ComfyUI"
COMFY_SHA = "8d534945ebd53cff61e8def81757c6a6c1b9cf2d"
GGUF_SHA = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"


def prepare() -> None:
    """Install pinned ComfyUI nodes and link the three local model files."""
    require_weights(WEIGHTS, "anima-gguf")
    checkout(COMFY, "https://github.com/comfyanonymous/ComfyUI.git", COMFY_SHA)
    checkout(COMFY / "custom_nodes/ComfyUI-GGUF", "https://github.com/city96/ComfyUI-GGUF.git", GGUF_SHA)
    python = venv_python(COMFY / ".venv")
    requirements = [
        line.strip()
        for line in (COMFY / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#") and not line.startswith("comfyui-workflow-templates==")
    ]
    install(python, *requirements, "gguf")
    install(python, "--no-deps", "comfyui-workflow-templates==0.11.70")
    install(
        python,
        "comfyui-workflow-templates-core==0.3.361",
        "comfyui-workflow-templates-json==0.1.96",
        "comfyui-workflow-templates-media-api==0.3.84",
    )
    for source, folder in zip(WEIGHTS, ("diffusion_models", "text_encoders", "vae"), strict=True):
        link_weight(source, COMFY / "models" / folder / source.name)
    print(COMFY)


def workflow(prompt: str, width: int, height: int, steps: int, seed: int) -> dict[str, Any]:
    """Build the stock Anima node graph with the GGUF denoiser loader."""
    return {
        "1": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": Path(FILES[0]).name},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": Path(FILES[1]).name, "type": "stable_diffusion"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": Path(FILES[2]).name}},
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "sgm_uniform",
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "denoise": 1.0,
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": "anima-turbo"},
        },
    }


def api_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read a local ComfyUI API response with a bounded HTTP timeout."""
    if not url.startswith(("http://", "https://")):
        msg = "ComfyUI server must be an HTTP(S) URL"
        raise ValueError(msg)
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})  # noqa: S310
    with urlopen(request, timeout=30) as response:  # noqa: S310
        return json.load(response)


def generate(args: argparse.Namespace, target: Path) -> None:
    """Queue one render and copy its saved PNG into the requested path."""
    if min(args.width, args.height) < 64 or args.width % 64 or args.height % 64:
        msg = "Width and height must be positive multiples of 64"
        raise ValueError(msg)
    if not 4 <= args.steps <= 8:
        msg = "Anima Turbo recommends 4 to 8 steps"
        raise ValueError(msg)
    server = args.server.rstrip("/")
    submission = api_json(
        f"{server}/prompt",
        {"prompt": workflow(args.prompt, args.width, args.height, args.steps, args.seed)},
    )
    prompt_id = submission["prompt_id"]
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        result = api_json(f"{server}/history/{prompt_id}").get(prompt_id)
        if result:
            if result["status"]["status_str"] != "success":
                msg = f"ComfyUI render failed: {result['status']}"
                raise RuntimeError(msg)
            item = result["outputs"]["9"]["images"][0]
            folder = (COMFY / "output").resolve()
            source = (folder / item.get("subfolder", "") / item["filename"]).resolve()
            if not source.is_relative_to(folder):
                msg = "ComfyUI returned a path outside its output folder"
                raise ValueError(msg)
            if Path(args.output).is_file() and source.samefile(args.output):
                msg = "Output and ComfyUI input are the same file"
                raise ValueError(msg)
            shutil.copyfile(source, target)
            return
        time.sleep(1)
    msg = f"ComfyUI prompt {prompt_id} did not finish within {args.timeout}s"
    raise TimeoutError(msg)


def main() -> int:
    """Expose model status, download, local server, and text-to-image inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    sub.add_parser("prepare")
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8188)
    cmd = sub.add_parser("t2i")
    cmd.add_argument("--prompt", required=True)
    cmd.add_argument("--output", required=True)
    add_bool(cmd, "overwrite")
    cmd.add_argument("--width", type=int, default=512)
    cmd.add_argument("--height", type=int, default=512)
    cmd.add_argument("--steps", type=int, default=6)
    cmd.add_argument("--seed", type=int, default=42)
    cmd.add_argument("--server", default="http://127.0.0.1:8188")
    cmd.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.action == "models":
        model_status("anima-turbo-q4_k_m", WEIGHTS)
    elif args.action == "download":
        from huggingface_hub import hf_hub_download

        download_files(REPO, FILES, hf_hub_download)
    elif args.action == "prepare":
        prepare()
    elif args.action == "serve":
        require_weights(WEIGHTS, "anima-gguf")
        subprocess.run(  # noqa: S603
            [
                str(venv_python(COMFY / ".venv")),
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                str(args.port),
                "--disable-auto-launch",
            ],
            cwd=COMFY,
            check=True,
        )
    else:
        require_weights(WEIGHTS, "anima-gguf")
        with staged_output(args.output, args.overwrite, *WEIGHTS) as target:
            generate(args, target)
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
