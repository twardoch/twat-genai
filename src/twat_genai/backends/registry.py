# this_file: src/twat_genai/backends/registry.py
"""Name-to-backend table. Listing backends never imports one."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, get_args

from twat_genai.backends.base import Backend, BackendError, Operation, Route

OPERATIONS: tuple[Operation, ...] = get_args(Operation)


@dataclass(frozen=True)
class BackendSpec:
    """Where a backend lives, plus the class attributes needed without importing it."""

    target: str  # "module:Class", relative to twat_genai.backends
    route: Route
    operations: frozenset[Operation]


BACKENDS: dict[str, BackendSpec] = {
    "arliai": BackendSpec("arliai:ArliAIBackend", "api", frozenset({"t2i", "i2i"})),
    "chutes": BackendSpec("chutes:ChutesBackend", "api", frozenset({"t2i", "i2i", "t2v", "i2v"})),
    "fal": BackendSpec("fal.backend:FalBackend", "api", frozenset({"t2i", "i2i"})),
    "gemini": BackendSpec("gemini:GeminiBackend", "api", frozenset({"t2i", "i2i"})),
    "modelslab": BackendSpec("modelslab:ModelsLabBackend", "api", frozenset({"t2i", "i2i"})),
    "openai": BackendSpec("openai:OpenAIBackend", "api", frozenset({"t2i", "i2i"})),
    "poe": BackendSpec("poe:PoeBackend", "api", frozenset({"i2v"})),
    "pollinations": BackendSpec("pollinations:PollinationsBackend", "api", frozenset({"t2i", "i2i"})),
    "quotio-gpt": BackendSpec("quotio_gpt:QuotioGPTBackend", "api", frozenset({"t2i", "i2i"})),
    "quotio-grok": BackendSpec("quotio_grok:QuotioGrokBackend", "api", frozenset({"t2i", "i2i", "t2v", "i2v"})),
    "quotio-nano": BackendSpec("quotio_nano:QuotioNanoBackend", "api", frozenset({"t2i", "i2i"})),
    "heygen": BackendSpec("heygen:HeyGenBackend", "plan", frozenset({"t2v", "i2v"})),
    "higgsfield": BackendSpec("higgsfield:HiggsfieldBackend", "plan", frozenset(OPERATIONS)),
    "kling": BackendSpec("kling:KlingBackend", "plan", frozenset(OPERATIONS)),
    "local": BackendSpec("local:LocalBackend", "local", frozenset({"t2i", "i2i"})),
    "magnific": BackendSpec("magnific:MagnificBackend", "plan", frozenset(OPERATIONS)),
    "pika": BackendSpec("pika:PikaBackend", "plan", frozenset(OPERATIONS)),
    "pika-api": BackendSpec("pika:PikaAPIBackend", "api", frozenset(OPERATIONS)),
    "pixverse": BackendSpec("pixverse:PixverseBackend", "plan", frozenset(OPERATIONS)),
    "pollo": BackendSpec("pollo:PolloBackend", "plan", frozenset(OPERATIONS)),
    "pollo-cli": BackendSpec("pollo_cli:PolloCLIBackend", "plan", frozenset(OPERATIONS)),
    "runway": BackendSpec("runway:RunwayBackend", "plan", frozenset(OPERATIONS)),
    "tobyflow": BackendSpec("tobyflow:TobyFlowBackend", "plan", frozenset({"t2i", "i2i"})),
}


def get_spec(name: str) -> BackendSpec:
    """Return the table entry for a name without importing the backend."""
    try:
        return BACKENDS[name]
    except KeyError:
        msg = f"Unknown backend {name!r}; choose one of: {', '.join(sorted(BACKENDS))}"
        raise BackendError(msg) from None


def get_backend(name: str) -> Backend:
    """Import and instantiate one backend."""
    module_name, _, class_name = get_spec(name).target.partition(":")
    module = import_module(f"twat_genai.backends.{module_name}")
    backend: Backend = getattr(module, class_name)()
    return backend


def check_operation(operation: str) -> None:
    """Reject anything that is not one of the four operations."""
    if operation not in OPERATIONS:
        msg = f"Unknown operation {operation!r}; choose one of: {', '.join(OPERATIONS)}"
        raise BackendError(msg)


def list_backends(operation: Operation | None = None) -> list[dict[str, Any]]:
    """List name, route and operations of each backend, optionally for one operation."""
    if operation is not None:
        check_operation(operation)
    return [
        {"name": name, "route": spec.route, "operations": [op for op in OPERATIONS if op in spec.operations]}
        for name, spec in sorted(BACKENDS.items())
        if operation is None or operation in spec.operations
    ]
