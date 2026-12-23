# this_file: src/twat_genai/backends/base.py
"""The contract every inference backend implements.

Rules that the types cannot express:

- ``generate`` submits each paid job exactly once and never resubmits.
- ``dry_run`` needs no API key, uploads nothing and returns the payload in ``raw``.
  Use placeholders such as ``<MODELSLAB_API_KEY>`` for credentials in the body.
- A job still running when ``generate`` stops waiting is returned as a result with
  ``job_id`` set, not raised as an error.
- ``job_id`` includes the operation and everything needed to find the job.
- ``query`` looks once, saves finished results as ``generate`` does, and never submits a job.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

Operation = Literal["t2i", "i2i", "t2v", "i2v"]
Route = Literal["api", "plan", "local"]
FAILED_STATES = frozenset(
    {
        "failed",
        "failure",
        "expired",
        "cancelled",
        "canceled",
        "rejected",
        "error",
        "aborted",
        "timeout",
        "timed_out",
        "timed-out",
        "denied",
        "blocked",
        "terminated",
    }
)


@dataclass(frozen=True)
class MediaRequest:
    """One generation request, independent of the backend that serves it."""

    operation: Operation
    prompt: str
    images: tuple[str, ...] = ()  # local paths or http(s) URLs
    model: str | None = None  # None = the backend's default
    output: Path | None = None  # file or directory; None = cwd, slug of prompt
    overwrite: bool = False
    dry_run: bool = False  # validate and return the payload; no network write
    params: Mapping[str, Any] = field(default_factory=dict)  # backend-specific, passed through


@dataclass(frozen=True)
class MediaResult:
    """What a backend produced, or the ID of the job that is still producing it."""

    backend: str
    operation: Operation
    files: tuple[Path, ...] = ()
    urls: tuple[str, ...] = ()
    job_id: str | None = None  # set when the job is still running
    raw: Mapping[str, Any] = field(default_factory=dict)


class BackendError(RuntimeError):
    """A backend failure the user can act on."""

    def __init__(self, message: str) -> None:
        from twat_genai.backends._secrets import redact_reply

        super().__init__(redact_reply(message))


class RunnerError(BackendError):
    """Preserve a failed local process's status for command-line callers."""

    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


class Backend(ABC):
    """One provider or local runtime. Instances take no constructor arguments."""

    name: ClassVar[str]
    route: ClassVar[Route]
    operations: ClassVar[frozenset[Operation]]

    @abstractmethod
    def models(self) -> list[dict[str, Any]]:
        """List the known models; each entry has at least ``id``."""

    @abstractmethod
    def generate(self, request: MediaRequest) -> MediaResult:
        """Run a request that `twat_genai.api.generate` has already validated."""

    def dry_run_result(self, request: MediaRequest, url: str, payload: Any) -> MediaResult:
        """Describe the request that would have been sent."""
        from twat_genai.backends._secrets import compact, redact

        raw = {"dry_run": True, "url": redact(url), "payload": compact(payload, shorten=False, reply=False)}
        return MediaResult(self.name, request.operation, raw=raw)

    def query(self, job_id: str, *, output: Path | None = None, overwrite: bool = False) -> MediaResult:  # noqa: ARG002
        """Look up a job that `generate` left running."""
        msg = f"Backend {self.name!r} has no resumable jobs; cannot query {job_id!r}"
        raise BackendError(msg)
