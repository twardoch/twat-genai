#!/usr/bin/env -S uv run -s
# /// script
# dependencies = ["huggingface_hub"]
# requires-python = ">=3.12"
# ///
# this_file: src/twat_genai/runners/mindview.py
"""Serve the upstream Mindview painter with its locally stored GGUF weight."""

from __future__ import annotations

import argparse
import os
import subprocess

from _common import ROOT, checkout, download_files, link_weight, model_status, require_weights, run_cli

REPO = "mohsenvand/mindview-t2i-turbo"
WEIGHT = "mindview-t2i-turbo.gguf"
FILES = (WEIGHT,)
WEIGHTS = (ROOT / REPO / WEIGHT,)
UPSTREAM = ROOT / "_runtime/mindview"
MODEL_LINK = UPSTREAM / "static/models/mindview-t2i/model.gguf"
UPSTREAM_SHA = "28b17c2cb710a871e94b01c27c243c1bd524f19e"


def prepare() -> None:
    """Install the pinned upstream painter and link the local GGUF."""
    require_weights(WEIGHTS, "mindview")
    checkout(UPSTREAM, "https://github.com/NeoVand/mindview.git", UPSTREAM_SHA)
    link_weight(WEIGHTS[0], MODEL_LINK, relink=True)
    subprocess.run(["pnpm", "install", "--frozen-lockfile"], cwd=UPSTREAM, check=True)  # noqa: S607
    subprocess.run(["pnpm", "check"], cwd=UPSTREAM, check=True)  # noqa: S607
    print(UPSTREAM)


def serve(host: str, port: int) -> None:
    """Start the author's WebGPU painter with a local model URL."""
    require_weights(WEIGHTS, "mindview")
    if not (UPSTREAM / "package.json").is_file():
        msg = "Mindview upstream app missing, run twat-genai local mindview prepare"
        raise FileNotFoundError(msg)
    link_weight(WEIGHTS[0], MODEL_LINK, relink=True)
    env = {**os.environ, "MODELS": "local"}
    print(f"Open http://{host}:{port}/paint in a WebGPU-capable browser", flush=True)
    subprocess.run(  # noqa: S603
        ["pnpm", "dev", "--host", host, "--port", str(port)],  # noqa: S607
        cwd=UPSTREAM,
        env=env,
        check=True,
    )


def main() -> int:
    """Download the weight, report readiness, or launch the local painter."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("models")
    sub.add_parser("download")
    sub.add_parser("prepare")
    cmd = sub.add_parser("serve")
    cmd.add_argument("--host", default="127.0.0.1")
    cmd.add_argument("--port", type=int, default=5173)
    args = parser.parse_args()
    if args.action == "models":
        model_status("mindview-t2i-turbo", WEIGHTS)
    elif args.action == "download":
        from huggingface_hub import hf_hub_download

        download_files(REPO, FILES, hf_hub_download)
    elif args.action == "prepare":
        prepare()
    else:
        serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
