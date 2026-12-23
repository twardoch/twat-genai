# this_file: src/twat_genai/api.py
"""The public entry points, used by the CLI, twat_image and twat_video."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from twat_genai.backends.base import BackendError, MediaRequest, MediaResult, Operation
from twat_genai.backends.registry import check_operation, get_backend, get_spec


def _validate(request: MediaRequest, backend: str) -> None:
    """Reject requests that could not succeed, before the backend is imported."""
    check_operation(request.operation)
    supported = get_spec(backend).operations
    if request.operation not in supported:
        msg = f"Backend {backend!r} does not support {request.operation}; it supports: {', '.join(sorted(supported))}"
        raise BackendError(msg)
    if not request.prompt.strip():
        msg = "The prompt is empty"
        raise BackendError(msg)
    if request.operation in ("i2i", "i2v") and not request.images:
        msg = f"{request.operation} needs at least one input image"
        raise BackendError(msg)
    from twat_genai.backends._io import validate_output

    validate_output(request)


def generate(
    operation: Operation,
    prompt: str,
    *,
    backend: str,
    images: str | Path | Iterable[str | Path] = (),
    model: str | None = None,
    output: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    **params: Any,
) -> MediaResult:
    """Generate images or video with one backend.

    Args:
        operation: ``t2i``, ``i2i``, ``t2v`` or ``i2v``.
        prompt: What to generate; must not be empty.
        backend: A name from `list_backends`.
        images: Input images as local paths or http(s) URLs; one string counts as one image.
        model: Model ID or alias from `list_models`; None uses the backend's default.
        output: A file, or a directory (an existing one, or any path without a suffix).
        overwrite: Allow replacing existing files.
        dry_run: Validate and return the payload in ``raw`` without submitting anything.
        **params: Backend-specific settings, passed through.

    Raises:
        BackendError: Invalid request, missing credentials or extra, or provider failure.
    """
    sources = (images,) if isinstance(images, str | Path) else images
    request = MediaRequest(
        operation=operation,
        prompt=prompt,
        images=tuple(str(source) for source in sources),
        model=model,
        output=Path(output).expanduser() if output is not None else None,
        overwrite=overwrite,
        dry_run=dry_run,
        params=params,
    )
    _validate(request, backend)
    if not dry_run:
        from twat_genai.backends._io import prepare_output

        prepare_output(request)
    return get_backend(backend).generate(request)


def list_models(backend: str) -> list[dict[str, Any]]:
    """List a backend's models; each entry has at least ``id``."""
    return get_backend(backend).models()


def query(backend: str, job_id: str, *, output: str | Path | None = None, overwrite: bool = False) -> MediaResult:
    """Look once without submitting. Save finished results or return the still-running job ID."""
    from twat_genai.backends._output import check_existing

    target = Path(output).expanduser() if output is not None else None
    check_existing(target, overwrite)
    return get_backend(backend).query(job_id, output=target, overwrite=overwrite)
