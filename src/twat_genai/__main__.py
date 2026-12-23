# this_file: src/twat_genai/__main__.py
"""Fire CLI: ``twat-genai VERB`` and the matching ``twat-genai-VERB`` scripts."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict
from inspect import signature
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


def _boolean(value: str | bool) -> bool:
    """Parse boolean flags before Fire can coerce other literals."""
    if isinstance(value, bool):
        return value
    if value.lower() not in ("true", "false"):
        msg = f"Expected true or false, got {value!r}"
        raise BackendError(msg)
    return value.lower() == "true"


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


@SetParseFns(
    operation=str,
    prompt=str,
    prompt_file=str,
    backend=str,
    model=str,
    output=str,
    overwrite=_boolean,
    dry_run=_boolean,
    verbose=_boolean,
    params=_params,
)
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
    params: dict[str, Any] | None = None,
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
            **(params or {}),
        )
    finally:
        CLI_PROMPT_FILE.reset(token)
    _print_result(result)


def _backends(operation: Operation | None = None) -> None:
    """List backends with their route and operations, optionally for one operation."""
    _print_json(list_backends(operation))


@SetParseFns(backend=str)
def _models(backend: str) -> None:
    """List the models of one backend."""
    _print_json(api.list_models(backend))


@SetParseFns(backend=str, job_id=str, output=str, overwrite=_boolean)
def _query(backend: str, job_id: str, output: str | None = None, overwrite: bool = False) -> None:
    """Look up a job once and save completed media with the same options as generate."""
    _print_result(api.query(backend, job_id, output=output, overwrite=overwrite))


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


def _check_flags(command: Callable[..., None], args: list[str]) -> None:
    """Fire can call a function before complaining about unused flags."""
    flags = set(signature(command).parameters)
    for arg in args:
        if not arg.startswith("--") and not (arg.startswith("-") and arg[1:2].isalpha()):
            continue
        flag = arg.partition("=")[0]
        key = flag.removeprefix("--").replace("-", "_")
        if key not in flags:
            msg = f"Unknown or repeated option {flag}"
            if command is _generate:
                msg += ". Pass backend options through --params as a JSON object"
            raise BackendError(msg)
        flags.remove(key)


def _run(component: object, name: str) -> None:
    """Run Fire, printing backend errors on stderr with exit code 1."""
    args = sys.argv[1:]
    _set_log_level("WARNING")
    try:
        command = component.get(args[0]) if isinstance(component, dict) and args else component
        if "--help" in args or "-h" in args:
            verb = args[:1] if isinstance(component, dict) and args[0] in component else []
            args = [*verb, "--", "--help"]
        elif command is None:
            msg = f"Unknown command {args[0]!r}"
            raise BackendError(msg)
        elif "-" in args:
            msg = "The Fire separator '-' can hide command options and is not supported"
            raise BackendError(msg)
        elif command is _generate or command is _query:
            _check_flags(command, args)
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
