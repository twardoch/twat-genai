# this_file: src/twat_genai/__init__.py
"""twat-genai: one interface to image and video generation backends.

    from twat_genai import generate

    result = generate("t2i", "a red panda", backend="fal", size="1024x768")
    print(result.files)

Importing this package loads no backend and no provider SDK.
"""

from __future__ import annotations

from twat_genai.__version__ import __version__
from twat_genai.api import generate, list_models, query
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult, Operation, Route
from twat_genai.backends.registry import get_backend, list_backends


def main() -> None:
    """Run the CLI; the twat host calls this for ``twat genai``."""
    from twat_genai.__main__ import main as cli_main

    cli_main()


__all__ = [
    "Backend",
    "BackendError",
    "MediaRequest",
    "MediaResult",
    "Operation",
    "Route",
    "__version__",
    "generate",
    "get_backend",
    "list_backends",
    "list_models",
    "main",
    "query",
]
