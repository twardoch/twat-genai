# this_file: src/twat_genai/backends/_quotio.py
"""Shared Quotio endpoint and OpenAI-compatible image backend."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, ClassVar

from twat_genai.backends import _io
from twat_genai.backends.base import MediaRequest
from twat_genai.backends.openai import OpenAIBackend

DEFAULT_BASE_URL = "http://127.0.0.1:8317/v1"
TIMEOUT = 1200.0


def base_url() -> str:
    """Return the configured proxy root without a trailing slash."""
    return (os.environ.get("TWAT_QUOTIO_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/")


class QuotioImagesBackend(OpenAIBackend):
    """OpenAI-compatible images through the Quotio proxy."""

    key_name = "QUOTIO_API_KEY"
    timeout = TIMEOUT
    default_model: ClassVar[str]
    model_ids: ClassVar[tuple[str, ...]]

    def base_url(self) -> str:
        return base_url()

    def models(self) -> list[dict[str, Any]]:
        return [{"id": model} for model in self.model_ids]

    def payload(self, request: MediaRequest) -> dict[str, Any]:
        params = {"n": 1, **request.params}
        if dim := params.pop("dim", None):
            params["size"] = "{}x{}".format(*_io.parse_size(dim))
        return super().payload(replace(request, model=request.model or self.default_model, params=params))
