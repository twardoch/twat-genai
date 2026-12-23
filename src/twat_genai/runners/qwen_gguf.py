#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=0.35"]
# ///
# this_file: src/twat_genai/runners/qwen_gguf.py
"""Run Qwen-Image-2.1 GGUF denoisers with stable-diffusion.cpp on Apple Silicon."""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

UC_REPO = "abenzerps/Qwen-Image-2.1-Uncensored-GGUF"
UNSLOTH_REPO = "unsloth/Qwen-Image-2.1-GGUF"
VIGGLE_REPO = "Abiray/Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-GGUF"
ENCODER_REPO = "unsloth/Qwen3-VL-8B-Instruct-GGUF"
QUANTS = ("Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_XL", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q6_K_XL", "Q8_0")
UC_QUANTS = ("Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
VIGGLE_QUANTS = ("Q3_K_M", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0")
ENCODER_FILE = "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"
VISION_FILE = "mmproj-F16.gguf"
VAE_FILE = "vae/qwen_image_2.1_vae_bf16.safetensors"
ADAPTERS = {
    "turbo8": (
        "chriswritescode/Turbo8-LoRA-Qwen-Image-2.1",
        "turbo8_lora_step2500.safetensors",
        8,
    ),
    "pruna-8": (
        "PrunaAI/Pruna-Qwen-Image-2.1",
        "p_qwen_image_2.1_8step_v0.1.safetensors",
        8,
    ),
    "pruna-5": (
        "PrunaAI/Pruna-Qwen-Image-2.1",
        "p_qwen_image_2.1_5step_v0.1.safetensors",
        5,
    ),
    "outpaint": (
        "ausboss/Qwen-Image-2.1-Outpaint-LoRA",
        "qwen-image-2.1-outpaint-v2.safetensors",
        25,
    ),
    "remover": (
        "prithivMLmods/Qwen-Image-2.1-Object-Remover-Bbox-turbo",
        "Qwen-Image-2.1-Object-Remover-Bbox-turbo-4000.safetensors",
        40,
    ),
    "mover": (
        "prithivMLmods/Qwen-Image-2.1-Object-Mover-Bbox-Preview",
        "Qwen-Image-2.1-Object-Mover-Bbox-Preview-5000.safetensors",
        40,
    ),
    "exposure": (
        "prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA",
        "Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors",
        40,
    ),
    "nsfw": ("Wickedlizerd/NSFW-Qwen-Image-2.1-LoRA", "nsfw_qwen_21.safetensors", 25),
    "consistency": (
        "ausboss/Qwen-Image-2.1-Consistency-LoRA",
        "qwen-image-2.1-consistency.safetensors",
        25,
    ),
}
SIGMAS = {
    "viggle": "1,0.9375,0.875,0.75,0.5,0.25,0",
    "pruna-8": "1,0.9333333333,0.8571428571,0.7692307692,0.6666666667,0.5454545455,0.4,0.2222222222,0",
    "pruna-5": "1,0.94,0.8571428571,0.6666666667,0.4,0",
}


def model_file(model: str) -> tuple[str, str]:
    """Map a public model alias to the exact Hub repo and denoiser filename."""
    family, _, quant = model.partition("-")
    quant = quant.upper()
    if family == "uc" and quant in UC_QUANTS:
        return UC_REPO, f"qwen-image-2.1-UC-{quant}.gguf"
    if family == "unsloth" and quant in QUANTS:
        return UNSLOTH_REPO, f"qwen-image-2.1-{quant}.gguf"
    if family == "viggle" and quant in VIGGLE_QUANTS:
        return VIGGLE_REPO, f"qwen_image_2.1_turbo_{quant}.gguf"
    msg = f"Unknown model {model!r}; run 'models' for supported aliases"
    raise ValueError(msg)


def download(repo: str, filename: str) -> Path:
    """Fetch one model file into its canonical volume directory, resuming if needed."""
    from _common import ROOT
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, filename=filename, local_dir=ROOT / repo))


def dimensions(dim: str) -> tuple[int, int]:
    """Accept explicit pixels or a ratio, keeping sd-cli's 32-pixel grid."""
    parts = dim.lower().split(":" if ":" in dim else "x")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        msg = "--dim must be WIDTHxHEIGHT or WIDTH:HEIGHT"
        raise ValueError(msg)
    width, height = map(int, parts)
    if ":" in dim:
        if not width or not height:
            msg = "Aspect ratio values must be positive"
            raise ValueError(msg)
        width, height = round(32 * (width / height) ** 0.5) * 32, round(32 * (height / width) ** 0.5) * 32
    if min(width, height) < 32 or width % 32 or height % 32:
        msg = "Image dimensions must be positive multiples of 32"
        raise ValueError(msg)
    return width, height


def model_files(args: argparse.Namespace) -> dict[str, Path]:
    """Collect all inputs before handing any filenames to sd-cli."""
    from _common import ROOT, require_weights

    paths = {
        "diffusion": ROOT.joinpath(*model_file(args.model)),
        "llm": Path(args.llm) if args.llm else ROOT / ENCODER_REPO / ENCODER_FILE,
        "vae": Path(args.vae) if args.vae else ROOT / UC_REPO / VAE_FILE,
    }
    options = ["--model", args.model]
    if args.image:
        paths["vision"] = Path(args.llm_vision) if args.llm_vision else ROOT / ENCODER_REPO / VISION_FILE
    if args.lora:
        repo, filename, _ = ADAPTERS[args.lora]
        paths["adapter"] = ROOT / repo / filename
        options.extend(["--lora", args.lora])
    if not args.dry_run:
        require_weights(paths.values(), "qwen-gguf", *options)
    return paths


def sampling(model: str, lora: str | None, steps: int | None, cfg_scale: float | None) -> tuple[int, float]:
    """Resolve the checkpoint's sampling settings for both preview and rendering."""
    viggle = model.startswith("viggle-")
    accelerated = viggle or lora in ("turbo8", "pruna-8", "pruna-5")
    if viggle and lora:
        msg = "The fused Viggle checkpoint cannot use an additional LoRA"
        raise ValueError(msg)
    adapter = ADAPTERS.get(lora) if lora else None
    preset_steps = 6 if viggle else adapter[2] if adapter else 20
    steps = steps if steps is not None else preset_steps
    if accelerated and steps != preset_steps:
        msg = f"{lora if lora else model} requires exactly {preset_steps} steps"
        raise ValueError(msg)
    cfg = cfg_scale if cfg_scale is not None else (1.0 if viggle or adapter else 6.0)
    if accelerated and cfg != 1.0:
        msg = "Accelerated models require --cfg-scale 1"
        raise ValueError(msg)
    return steps, cfg


def build_command(args: argparse.Namespace, files: dict[str, Path], output: Path | str) -> list[str]:
    """Build the documented sd-cli command and fail before an incomplete run."""
    from _common import find_sd_cli, sd_command

    lora = args.lora
    adapter = ADAPTERS.get(lora)
    steps, cfg = sampling(args.model, lora, args.steps, args.cfg_scale)
    binary = find_sd_cli(args.sd_cli, dry_run=args.dry_run)
    width, height = dimensions(args.dim)
    prompt = args.prompt
    if adapter:
        prompt += f" <lora:{Path(adapter[1]).stem}:{args.lora_strength}>"
    weights = (files["diffusion"], files["llm"], files["vae"])
    command = [
        *sd_command(binary, weights, prompt, width, height, steps, cfg),
        "--sampling-method",
        "euler",
        "--diffusion-fa",
        "-s",
        str(args.seed),
        "-o",
        str(output),
    ]
    if adapter:
        command += ["--lora-model-dir", str(files["adapter"].parent)]
    schedule = "viggle" if args.model.startswith("viggle-") else lora
    if schedule in SIGMAS:
        command += ["--sigmas", SIGMAS[schedule]]
    if lora == "nsfw":
        command[command.index("--sampling-method") + 1] = "er_sde"
        command += ["--scheduler", "beta"]
    if lora == "turbo8":
        command += ["--scheduler", "simple"]
    if args.image:
        image = Path(args.image)
        if not args.dry_run and not image.is_file():
            msg = f"Input image not found: {image}"
            raise FileNotFoundError(msg)
        command += ["--llm_vision", str(files["vision"]), "-r", str(image)]
    return command


def main() -> int:
    """Expose models, downloads, text generation and image editing."""
    from _common import (
        ROOT,
        add_bool,
        default_output,
        enhance_prompt,
        enhancer_weights,
        model_status,
        staged_output,
        weights_ready,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List supported model aliases and local status")
    fetch = sub.add_parser("download", help="Download a denoiser and shared encoder/VAE")
    fetch.add_argument("--model", default="uc-q4_k_m")
    fetch.add_argument("--lora", choices=ADAPTERS)
    for mode in ("t2i", "i2i"):
        cmd = sub.add_parser(mode, help="Generate an image" if mode == "t2i" else "Edit an image")
        cmd.add_argument("--prompt", required=True)
        cmd.add_argument("--model", default="uc-q4_k_m")
        cmd.add_argument("--image", required=mode == "i2i")
        cmd.add_argument("--output")
        cmd.add_argument("--dim", default="1024x1024")
        cmd.add_argument("--steps", type=int)
        cmd.add_argument("--cfg-scale", type=float)
        cmd.add_argument("--lora", choices=ADAPTERS)
        cmd.add_argument("--lora-strength", type=float, default=1.0)
        cmd.add_argument("--seed", type=int, default=-1)
        cmd.add_argument("--llm")
        cmd.add_argument("--llm-vision")
        cmd.add_argument("--vae")
        cmd.add_argument("--sd-cli")
        add_bool(cmd, "dry-run")
        add_bool(cmd, "enhance")
        add_bool(cmd, "overwrite")
    args = parser.parse_args()
    if args.command == "models":
        for family, quants in (
            ("uc", UC_QUANTS),
            ("unsloth", QUANTS),
            ("viggle", VIGGLE_QUANTS),
        ):
            for quant in quants:
                alias = f"{family}-{quant.lower()}"
                repo, filename = model_file(alias)
                model_status(alias, [ROOT / repo / filename])
        for alias, (repo, filename, steps) in ADAPTERS.items():
            print(f"lora:{alias}\t{'ready' if weights_ready([ROOT / repo / filename]) else 'missing'}\t{steps} steps")
        return 0
    if args.command == "download":
        repo, filename = model_file(args.model)
        for source, file in (
            (repo, filename),
            (ENCODER_REPO, ENCODER_FILE),
            (ENCODER_REPO, VISION_FILE),
            (UC_REPO, VAE_FILE),
        ):
            print(download(source, file), flush=True)
        if args.lora:
            source, file, _ = ADAPTERS[args.lora]
            print(download(source, file), flush=True)
        return 0
    if args.steps is not None and args.steps < 1:
        msg = "--steps must be positive"
        raise ValueError(msg)
    if args.lora_strength <= 0:
        msg = "--lora-strength must be positive"
        raise ValueError(msg)
    files = model_files(args)
    args.output = args.output or default_output(args.prompt, f"qwen21-{args.model}-")
    if args.dry_run:
        print(shlex.join(build_command(args, files, args.output)))
        return 0
    with staged_output(
        args.output, args.overwrite, args.image, args.sd_cli, *files.values(), *enhancer_weights(args)
    ) as temp:
        if args.enhance:
            result = enhance_prompt(args)
            args.prompt = result["rewritten_prompt"]
            if args.dim == "1024x1024" and result.get("wh_ratio"):
                args.dim = result["wh_ratio"]
        subprocess.run(build_command(args, files, temp), check=True)  # noqa: S603 - sd-cli argv
    print(args.output)
    return 0


if __name__ == "__main__":
    from _common import run_cli

    raise SystemExit(run_cli(main))
