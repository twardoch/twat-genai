# this_file: src/twat_genai/__main__.py
"""Fire CLI: ``twat-genai VERB`` and the matching ``twat-genai-VERB`` scripts."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import fire  # type: ignore[import-untyped]
from fire.decorators import SetParseFns  # type: ignore[import-untyped]
from loguru import logger

from twat_genai import api
from twat_genai.backends.base import BackendError, MediaResult, Operation
from twat_genai.backends.registry import list_backends


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _print_result(result: MediaResult) -> None:
    from twat_genai.backends._io import compact

    _print_json(asdict(result) | {"raw": compact(result.raw)})


def _image_list(images: str | Iterable[Any] | None) -> list[str]:
    """Accept one path or URL, comma-separated paths, or a Fire list."""
    if not images:
        return []
    if not isinstance(images, str):
        return [str(image) for image in images]
    if images.startswith(("http://", "https://")) or Path(images).is_file():
        return [images]
    return [part.strip() for part in images.split(",") if part.strip()]


def _boolean(value: Any) -> Any:
    """Read ``true`` and ``false`` in any case. Fire knows only ``True`` and ``False``."""
    return {"true": True, "false": False}.get(value.strip().lower(), value) if isinstance(value, str) else value


@SetParseFns(operation=str, prompt=str, prompt_file=str, backend=str, model=str, output=str)
def _generate(
    operation: Operation,
    prompt: str | None = None,
    prompt_file: str | None = None,
    backend: str | None = None,
    images: Any = None,
    model: str | None = None,
    output: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    **params: Any,
) -> None:
    """Generate images or video and print the result as JSON.

    Any other --flag goes to the backend, for example --size=1024x768 or --lora=NAME.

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
    """
    from twat_genai.backends._io import combine_prompt

    _set_log_level("DEBUG" if _boolean(verbose) else "WARNING")
    if not backend:
        names = ", ".join(entry["name"] for entry in list_backends(operation))
        msg = f"Choose a --backend for {operation}: {names}"
        raise BackendError(msg)
    result = api.generate(
        operation,
        combine_prompt(prompt, prompt_file),
        backend=backend,
        images=_image_list(images),
        model=model,
        output=output,
        overwrite=_boolean(overwrite),
        dry_run=_boolean(dry_run),
        **{name: _boolean(value) for name, value in params.items()},
    )
    _print_result(result)


def _backends(operation: Operation | None = None) -> None:
    """List backends with their route and operations, optionally for one operation."""
    _print_json(list_backends(operation))


@SetParseFns(backend=str)
def _models(backend: str) -> None:
    """List the models of one backend."""
    _print_json(api.list_models(backend))


@SetParseFns(backend=str, job_id=str)
def _query(backend: str, job_id: str) -> None:
    """Look up a job that `generate` left running and print its state and URLs."""
    _print_result(api.query(backend, job_id))


def _version() -> None:
    """Print the package version."""
    from twat_genai.__version__ import __version__

    print(__version__)


COMMANDS: dict[str, Callable[..., None]] = {
    "generate": _generate,
    "backends": _backends,
    "models": _models,
    "query": _query,
    "version": _version,
}


def _set_log_level(level: str) -> None:
    logger.remove()
    logger.add(sys.stderr, level=level)


def _run(component: object, name: str) -> None:
    """Run Fire, printing backend errors on stderr with exit code 1.

    ``--help`` moves behind ``--``: otherwise ``generate`` would take it for a backend
    param and submit a paid job.
    """
    args = sys.argv[1:]
    own = args[: args.index("--")] if "--" in args else args
    if "--help" in own or "-h" in own:
        verb = own[:1] if isinstance(component, dict) and own[0] in component else []
        args = [*verb, "--", "--help"]
    _set_log_level("WARNING")
    try:
        fire.Fire(component, command=args, name=name)
    except BackendError as err:
        print(f"Error: {err}", file=sys.stderr)
        raise SystemExit(1) from err


def main() -> None:
    """Entry point for twat-genai."""
    _run(COMMANDS, "twat-genai")


def cmd_generate() -> None:
    """Entry point for twat-genai-generate."""
    _run(_generate, "twat-genai-generate")


def cmd_backends() -> None:
    """Entry point for twat-genai-backends."""
    _run(_backends, "twat-genai-backends")


def cmd_models() -> None:
    """Entry point for twat-genai-models."""
    _run(_models, "twat-genai-models")


def cmd_query() -> None:
    """Entry point for twat-genai-query."""
    _run(_query, "twat-genai-query")


def cmd_version() -> None:
    """Entry point for twat-genai-version."""
    _run(_version, "twat-genai-version")


if __name__ == "__main__":
    main()
