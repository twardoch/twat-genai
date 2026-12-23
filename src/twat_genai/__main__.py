# this_file: src/twat_genai/__main__.py
"""Shared twat CLI: ``twat-genai VERB`` and the matching ``twat-genai-VERB`` scripts."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from inspect import signature
from pathlib import Path
from typing import Any

from loguru import logger
from twat.common.cli import run_cli  # type: ignore[attr-defined]  # public host re-export

from twat_genai import api
from twat_genai.backends.base import BackendError, MediaResult, Operation, RunnerError
from twat_genai.backends.registry import list_backends
from twat_genai.service import service


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _print_result(result: MediaResult) -> None:
    from twat_genai.backends._io import compact

    _print_json(asdict(result) | {"raw": compact(result.raw)})
    if failures := result.raw.get("failures"):
        for failure in failures:
            print(failure, file=sys.stderr)
        if result.files:
            print("Saved:", *result.files, file=sys.stderr)
        if result.job_id:
            print("Unfinished:", result.job_id, result.raw.get("status", ""), file=sys.stderr)
        raise SystemExit(1)


def _image_list(images: str | list[str] | None) -> list[str]:
    """Accept one path or URL, comma-separated paths, or a bracketed list."""
    if not images:
        return []
    if isinstance(images, list):
        return images
    if images.startswith(("http://", "https://")) or Path(images).is_file():
        return [images]
    return [part.strip() for part in images.split(",") if part.strip()]


def _params(value: str) -> dict[str, Any]:
    """Keep JSON types and prevent backend options from overriding the CLI."""
    try:
        params = json.loads(value)
    except ValueError:
        params = None
    if not isinstance(params, dict):
        msg = "--params expects a JSON object"
        raise BackendError(msg)
    if reserved := params.keys() & signature(_generate).parameters.keys():
        msg = f"Use CLI flags for {', '.join(sorted(reserved))} outside --params"
        raise BackendError(msg)
    return params


def _generate(
    operation: Operation,
    prompt: str | None = None,
    prompt_file: str | None = None,
    backend: str | None = None,
    images: str | list[str] | None = None,
    model: str | None = None,
    output: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    params: str | None = None,
) -> None:
    """Generate images or video and print the result as JSON.

    Args:
        operation: t2i, i2i, t2v or i2v.
        prompt: The prompt; follows the prompt file's text if both are given.
        prompt_file: A UTF-8 text file with the prompt.
        backend: A name from `twat-genai backends`.
        images: Input path or URL; several as a.png,b.png or '["URL1","URL2"]'.
        model: A model ID or alias from `twat-genai models BACKEND`.
        output: A file or directory; the default is the current directory.
        overwrite: Replace an existing output file.
        dry_run: Print the payload without submitting anything.
        verbose: Log debug messages to stderr.
        params: Backend options as a JSON object, e.g. '{"size":"1024x768","seed":7}'.
    """
    from twat_genai.backends._io import combine_prompt
    from twat_genai.backends._output import CLI_PROMPT_FILE

    _set_log_level("DEBUG" if verbose else "WARNING")
    if not backend:
        names = ", ".join(entry["name"] for entry in list_backends(operation))
        msg = f"Choose a --backend for {operation}: {names}"
        raise BackendError(msg)
    token = CLI_PROMPT_FILE.set(prompt_file)
    try:
        result = api.generate(
            operation,
            combine_prompt(prompt, prompt_file),
            backend=backend,
            images=_image_list(images),
            model=model,
            output=output,
            overwrite=overwrite,
            dry_run=dry_run,
            **(_params(params) if params is not None else {}),
        )
    except RunnerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(exc.returncode) from exc
    finally:
        CLI_PROMPT_FILE.reset(token)
    _print_result(result)


def _backends(operation: Operation | None = None) -> None:
    """List backends with their route and operations, optionally for one operation."""
    _print_json(list_backends(operation))


def _models(backend: str) -> None:
    """List the models of one backend."""
    _print_json(api.list_models(backend))


def _query(backend: str, job_id: str, output: str | None = None, overwrite: bool = False) -> None:
    """Look up a job once and save completed media with the same options as generate."""
    _set_log_level("WARNING")
    _print_result(api.query(backend, job_id, output=output, overwrite=overwrite))


def _local(runner: str, *args: str) -> None:
    """Pass arguments to a local runner, e.g. local qwen-gguf download."""
    from twat_genai.backends.local import run_local

    raise SystemExit(run_local(runner, args))


def _version() -> None:
    """Print the package version."""
    from twat_genai.__version__ import __version__

    print(__version__)


COMMANDS: dict[str, Callable[..., None]] = {
    "generate": _generate,
    "backends": _backends,
    "models": _models,
    "query": _query,
    "service": service,
    "local": _local,
    "version": _version,
}


def _set_log_level(level: str) -> None:
    logger.remove()
    logger.add(sys.stderr, level=level)


def main() -> None:
    """Entry point for twat-genai."""
    if sys.argv[1:2] == ["local"]:
        _dispatch_local(sys.argv[2:], "twat-genai local")
    else:
        run_cli(COMMANDS, name="twat-genai")


def _dispatch_local(args: list[str], name: str) -> None:
    # Let the runner parse its own flags. Keep launcher help free of child processes.
    options = args[: args.index("--")] if "--" in args else args
    if not any(arg in ("-h", "-help", "--help") or arg.startswith("--help=") for arg in options):
        args = ["--", *args]
    run_cli(_local, name=name, argv=args)


def cmd_local() -> None:
    """Entry point for twat-genai-local."""
    _dispatch_local(sys.argv[1:], "twat-genai-local")


def cmd_generate() -> None:
    """Entry point for twat-genai-generate."""
    run_cli(_generate, name="twat-genai-generate")


def cmd_backends() -> None:
    """Entry point for twat-genai-backends."""
    run_cli(_backends, name="twat-genai-backends")


def cmd_models() -> None:
    """Entry point for twat-genai-models."""
    run_cli(_models, name="twat-genai-models")


def cmd_query() -> None:
    """Entry point for twat-genai-query."""
    run_cli(_query, name="twat-genai-query")


def cmd_service() -> None:
    """Entry point for twat-genai-service."""
    run_cli(service, name="twat-genai-service")


def cmd_version() -> None:
    """Entry point for twat-genai-version."""
    run_cli(_version, name="twat-genai-version")


if __name__ == "__main__":
    main()
