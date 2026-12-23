#!/usr/bin/env -S uv run -s
# /// script
# requires-python = ">=3.12"
# dependencies = ["fire", "rich", "loguru", "python-slugify", "pathvalidate", "mlx-gen>=0.30.1", "mlx-lm>=0.31.3", "huggingface_hub", "pillow"]
# ///
# this_file: src/twat_genai/runners/bonsai_mlx.py
"""Generate with PrismML Bonsai Image via mlx-gen on Apple Silicon."""

from __future__ import annotations

import argparse
import gc
import json
import secrets
import sys
from pathlib import Path

from _common import (
    ROOT,
    add_bool,
    bonsai_options,
    default_output,
    parse_dim,
    read_prompt,
    require_weights,
    run_cli,
    staged_output,
)

MODELS = {
    "bonsai-image-ternary": (
        "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "FLUX.2 Klein 4B, ternary QAT, 2-bit packed (recommended)",
    ),
    "bonsai-image-binary": (
        "prism-ml/bonsai-image-binary-4B-mlx-1bit",
        "FLUX.2 Klein 4B, binary QAT, 1-bit packed (needs MLX 1-bit kernel)",
    ),
}
DEFAULT_MODEL = "bonsai-image-ternary"
LLM_REPOS = (
    "inductiveML/Ternary-Bonsai-27B-mlx-lossless-1.75bpw",
    "prism-ml/Ternary-Bonsai-27B-mlx-2bit",
)
ENHANCE_SYSTEM = (
    "You rewrite short image prompts into one vivid, concrete paragraph for a text-to-image "
    "model. Describe subject, setting, lighting, composition, lens and style. Do not add "
    "negatives, do not use lists, do not explain. Output only the rewritten prompt."
)


def download(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    if args.llm:
        repo = LLM_REPOS[0]
        patterns = None
    else:
        from mflux.models.bonsai_image.weights import BonsaiImageWeightDefinition

        repo = MODELS[args.model][0]
        patterns = BonsaiImageWeightDefinition.get_download_patterns()
    print(snapshot_download(repo_id=repo, allow_patterns=patterns, local_dir=ROOT / repo))


def checkpoint_files(path: Path, *download_args: str) -> list[Path]:
    """Packed checkpoint layouts vary between releases."""
    weights = list(path.rglob("*.safetensors"))
    indices = list(path.rglob("*.safetensors.index.json"))
    for index in indices:
        shards = json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        weights.extend(index.parent / name for name in set(shards))
    inputs = (weights or [path / "*.safetensors"]) + indices
    require_weights(inputs, "bonsai-mlx", *download_args)
    return inputs


def enhancer_model(llm: str | None) -> tuple[Path, list[Path]]:
    paths = [ROOT / repo for repo in LLM_REPOS]
    path = Path(llm).expanduser() if llm else next((p for p in paths if any(p.rglob("*.safetensors"))), paths[0])
    return path, checkpoint_files(path, "--llm")


def enhance_prompt(prompt: str, path: Path, max_tokens: int = 256) -> str:
    """Rewrite a prompt using local Ternary-Bonsai weights."""
    from mlx_lm import generate, load

    try:
        model, tokenizer = load(str(path), tokenizer_config={"trust_remote_code": True})
    except TypeError:
        model, tokenizer = load(str(path))
    messages = [
        {"role": "system", "content": ENHANCE_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    try:
        chat = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        chat = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    text = generate(model, tokenizer, prompt=chat, max_tokens=max_tokens, verbose=False)
    return text.split("</think>", 1)[-1].strip() or prompt


def render(args: argparse.Namespace, prompt: str, path: Path, target: Path) -> None:
    if args.low_ram:
        import mlx.core as mx

        mx.set_cache_limit(0)
    from mflux.models.bonsai_image import BonsaiImage
    from mflux.models.common.config import ModelConfig

    if args.verbose:
        print(f"Loading {args.model} from {path}", file=sys.stderr)
    bonsai = BonsaiImage(model_config=ModelConfig.from_name(model_name=args.model), model_path=str(path))
    if not hasattr(bonsai, "compiled_predict_cache"):
        # mlx-gen 0.30.x omits the cache that Flux2Klein.generate_image expects.
        from mflux.utils.compiled_predict_cache import CompiledPredictCache

        bonsai.compiled_predict_cache = CompiledPredictCache()
    width, height = parse_dim(args.dim, args.width, args.height)
    img = bonsai.generate_image(
        seed=args.seed,
        prompt=prompt,
        width=width,
        height=height,
        guidance=1.0,
        num_inference_steps=args.steps,
        image_path=args.image,
        image_strength=args.strength,
        scheduler="flow_match_euler_discrete",
    )
    img.save(path=str(target), export_json_metadata=False, overwrite=True)


def generate(args: argparse.Namespace) -> None:
    prompt = read_prompt(args.prompt, args.file_prompt)
    path = args.model_path.expanduser() if args.model_path else ROOT / MODELS[args.model][0]
    weights = checkpoint_files(path, "--model", args.model)
    if args.image is not None and not args.image.is_file():
        msg = f"Input image not found: {args.image}"
        raise FileNotFoundError(msg)
    if args.seed < 0:
        args.seed = secrets.randbits(32)
    if args.steps is None:
        args.steps = 8 if args.image is not None else 4
    if args.steps < 1:
        msg = "Steps must be positive"
        raise ValueError(msg)
    llm, shards = enhancer_model(args.llm) if args.enhance else (None, [])
    output = args.output or default_output(prompt)
    with staged_output(output, args.overwrite, args.image, args.file_prompt, *weights, *shards) as target:
        if llm:
            try:
                prompt = enhance_prompt(prompt, llm)
            except (RuntimeError, ValueError, ImportError) as exc:
                print(f"Prompt enhancement failed, using original prompt: {exc}", file=sys.stderr)
            gc.collect()
        render(args, prompt, path, target)
    print(f"Image saved: {output} (seed {args.seed})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models").add_argument("--format", choices=("simple", "table", "json"), default="simple")
    fetch = sub.add_parser("download")
    fetch.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    add_bool(fetch, "llm")
    add_bool(fetch, "verbose")
    enhance = sub.add_parser("enhance")
    enhance.add_argument("--prompt")
    enhance.add_argument("--file-prompt", "--file_prompt")
    enhance.add_argument("--llm")
    enhance.add_argument("--max-tokens", "--max_tokens", type=int, default=256)
    add_bool(enhance, "verbose")
    for mode in ("t2i", "i2i"):
        cmd = sub.add_parser(mode)
        bonsai_options(cmd, MODELS, mode)
        cmd.add_argument("--model-path", "--model_path", type=Path)
        add_bool(cmd, "low-ram")
        add_bool(cmd, "enhance")
    args = parser.parse_args()
    if args.command == "models":
        if args.format == "json":
            print(json.dumps({k: {"repo": repo, "description": desc} for k, (repo, desc) in MODELS.items()}, indent=2))
        else:
            for name, (repo, description) in MODELS.items():
                print(f"{name}\t{repo}\t{description}" if args.format == "table" else name)
    elif args.command == "download":
        download(args)
    elif args.command == "enhance":
        prompt = read_prompt(args.prompt, args.file_prompt)
        llm, _ = enhancer_model(args.llm)
        print(enhance_prompt(prompt, llm, args.max_tokens))
    else:
        generate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
