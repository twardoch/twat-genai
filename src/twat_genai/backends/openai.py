# this_file: src/twat_genai/backends/openai.py
"""OpenAI image generation over the Images REST API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-image-2"
EDIT_MODEL = "gpt-image-1"
MODEL_ALIASES = {"gpt": "gpt-image-2"}


class OpenAIBackend(Backend):
    """Image generation and editing with an optional mask. Params are API fields: ``size``, ``n``, ``quality``, ``output_format``…"""

    name = "openai"
    route = "api"
    operations = frozenset({"t2i", "i2i"})
    key_name = "OPENAI_API_KEY"
    timeout = _http.WRITE_TIMEOUT

    def base_url(self) -> str:
        """Use only the OpenAI endpoint configured for this key."""
        return (os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/")

    def models(self) -> list[dict[str, Any]]:
        """List known models with their aliases."""
        return [{"id": model, "alias": alias} for alias, model in MODEL_ALIASES.items()] + [{"id": EDIT_MODEL}]

    def payload(self, request: MediaRequest) -> dict[str, Any]:
        """Build the fields common to JSON and multipart requests."""
        params = {key: value for key, value in request.params.items() if value is not None}
        if (size := params.get("size")) is not None and size != "auto":
            params["size"] = "{}x{}".format(*_io.parse_size(size))
        if params.get("output_format") == "jpg":
            params["output_format"] = "jpeg"
        model = request.model or (EDIT_MODEL if request.operation == "i2i" else DEFAULT_MODEL)
        return {"model": MODEL_ALIASES.get(model, model), "prompt": request.prompt, **params}

    def generate(self, request: MediaRequest) -> MediaResult:
        """Generate images and save them."""
        edit = request.operation == "i2i"
        _io.check_image_count(request, 1 if edit else 0)
        payload = self.payload(request)
        mask = payload.pop("mask", None)
        sources = {}
        if edit:
            sources["image"] = request.images[0]
        if mask is not None:
            if not edit or not isinstance(mask, str | Path) or not str(mask).strip():
                msg = "mask requires i2i and an image path or URL"
                raise BackendError(msg)
            sources["mask"] = str(mask)
        endpoint = "edits" if edit else "generations"
        url = f"{self.base_url()}/images/{endpoint}"
        if request.dry_run:
            for source in sources.values():
                if not _io.is_url(source):
                    _io.image_file(source)
            return self.dry_run_result(request, url, payload | sources)
        headers = {"Authorization": f"Bearer {_io.api_key(self.key_name)}"}
        if edit:
            uploads = {key: _io.image_file(source) for key, source in sources.items()}
            raw = _http.submit_json(url, headers=headers, data=payload, files=uploads, timeout=self.timeout)
        else:
            raw = _http.submit_json(url, headers=headers, json=payload, timeout=self.timeout)
        files, urls = _io.save_media(_io.media_items(raw), request, raw=raw)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))
