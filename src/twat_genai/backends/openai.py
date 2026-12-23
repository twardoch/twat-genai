# this_file: src/twat_genai/backends/openai.py
"""OpenAI image generation over the Images REST API."""

from __future__ import annotations

import os
from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends.base import Backend, MediaRequest, MediaResult

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-image-2"
MODEL_ALIASES = {"gpt": "gpt-image-2"}


class OpenAIBackend(Backend):
    """Text to image. Params are API fields: ``size``, ``n``, ``quality``, ``output_format``…"""

    name = "openai"
    route = "api"
    operations = frozenset({"t2i"})

    def models(self) -> list[dict[str, Any]]:
        """List known models with their aliases."""
        return [{"id": model, "alias": alias} for alias, model in MODEL_ALIASES.items()]

    def payload(self, request: MediaRequest) -> dict[str, Any]:
        """Build the ``/images/generations`` body."""
        params = dict(request.params)
        if (size := params.get("size")) is not None and size != "auto":
            params["size"] = "{}x{}".format(*_io.parse_size(size))
        if params.get("output_format") == "jpg":
            params["output_format"] = "jpeg"
        model = request.model or DEFAULT_MODEL
        return {"model": MODEL_ALIASES.get(model, model), "prompt": request.prompt, **params}

    def generate(self, request: MediaRequest) -> MediaResult:
        """Generate images and save them."""
        _io.check_image_count(request, 0)
        payload = self.payload(request)
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL
        url = f"{base_url.rstrip('/')}/images/generations"
        if request.dry_run:
            return self.dry_run_result(request, url, payload)
        headers = {"Authorization": f"Bearer {_io.api_key('OPENAI_API_KEY')}"}
        raw = _http.parse_json(_http.post(url, headers=headers, json=payload))
        files, urls = _io.save_media(_io.media_items(raw), request)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))
