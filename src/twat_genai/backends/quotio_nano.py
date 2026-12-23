# this_file: src/twat_genai/backends/quotio_nano.py
"""Gemini image generation through the Quotio proxy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends._quotio import TIMEOUT, base_url
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult

DEFAULT_MODEL = "gemini-3.1-flash-image"


class QuotioNanoBackend(Backend):
    """Generate and edit Gemini images through Quotio Chat Completions."""

    name = "quotio-nano"
    route = "api"
    operations = frozenset({"t2i", "i2i"})

    def models(self) -> list[dict[str, Any]]:
        return [{"id": DEFAULT_MODEL}]

    def payload(self, request: MediaRequest) -> dict[str, Any]:
        params = dict(request.params)
        if dim := params.pop("dim", None):
            params["size"] = "{}x{}".format(*_io.parse_size(dim))
        if unknown := params.keys() - {"size", "quality", "output_format"}:
            msg = f"Unknown Quotio Nano option: {', '.join(sorted(unknown))}"
            raise BackendError(msg)
        content: str | list[dict[str, Any]] = request.prompt
        if request.images:
            source = request.images[0]
            image_url = source if request.dry_run and _io.is_url(source) else _io.data_uri(source)
            content = [
                {"type": "text", "text": request.prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        return {
            "model": request.model or DEFAULT_MODEL,
            "messages": [{"role": "user", "content": content}],
            **{key: value for key, value in params.items() if value is not None},
        }

    @staticmethod
    def response_images(raw: Mapping[str, Any]) -> list[str]:
        """Extract the proxy's Chat Completions image extension."""
        choices = raw.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else {}
        message = first.get("message", {}) if isinstance(first, Mapping) else {}
        if not isinstance(message, Mapping):
            message = {}
        images = message.get("images")
        found: list[str] = []
        if isinstance(images, list):
            for image in images:
                if not isinstance(image, Mapping) or not isinstance(image.get("image_url"), Mapping):
                    continue
                if isinstance(url := image["image_url"].get("url"), str) and url:
                    found.append(url)
        if found:
            return found
        reason = message.get("refusal") or message.get("content") or "no image or reason given"
        msg = f"Quotio Nano returned no image: {reason}"
        raise BackendError(msg)

    def generate(self, request: MediaRequest) -> MediaResult:
        _io.check_image_count(request, 0 if request.operation == "t2i" else 1)
        payload = self.payload(request)
        url = f"{base_url()}/chat/completions"
        if request.dry_run:
            return self.dry_run_result(request, url, payload)
        headers = {"Authorization": f"Bearer {_io.api_key('QUOTIO_API_KEY')}"}
        raw = _http.submit_json(url, headers=headers, timeout=TIMEOUT, json=payload)
        files, urls = _io.save_media(self.response_images(raw), request, raw=raw)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))
