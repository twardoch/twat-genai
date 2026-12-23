# this_file: src/twat_genai/backends/gemini.py
"""Gemini ("Nano Banana") image generation and editing over the REST API."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.1-flash-image-preview"
MODEL_ALIASES = {
    "nano": "gemini-3.1-flash-image-preview",
    "flash31": "gemini-3.1-flash-image-preview",
    "pro3": "gemini-3-pro-image-preview",
    "flash25": "gemini-2.5-flash-preview-image-generation",
}


class GeminiBackend(Backend):
    """Text to image, and editing with one or more input images.

    Params: ``aspect_ratio`` (``16:9``), ``image_size`` (``1K``, ``2K``, ``4K``) and
    ``thinking_level``. Any other param is added to ``generationConfig`` as given.
    """

    name = "gemini"
    route = "api"
    operations = frozenset({"t2i", "i2i"})

    def models(self) -> list[dict[str, Any]]:
        """List known models with their aliases."""
        return [{"id": model, "alias": alias} for alias, model in MODEL_ALIASES.items()]

    def payload(self, request: MediaRequest) -> dict[str, Any]:
        """Build the ``generateContent`` body: the prompt first, then the images in order."""
        params = dict(request.params)
        image_config = {
            "aspectRatio": params.pop("aspect_ratio", None),
            "imageSize": str(params.pop("image_size", None) or "").upper() or None,
        }
        config: dict[str, Any] = {"responseModalities": ["IMAGE", "TEXT"]}
        if image_config := {key: value for key, value in image_config.items() if value}:
            config["imageConfig"] = image_config
        if thinking := params.pop("thinking_level", None):
            config["thinkingConfig"] = {"thinkingLevel": thinking}
        parts: list[dict[str, Any]] = [{"text": request.prompt}]
        for source in request.images:
            data, mime = _io.read_media(source)
            parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}})
        return {"contents": [{"role": "user", "parts": parts}], "generationConfig": {**config, **params}}

    def generate(self, request: MediaRequest) -> MediaResult:
        """Generate or edit an image and save it."""
        if request.operation == "t2i":
            _io.check_image_count(request, 0)
        payload = self.payload(request)
        model = request.model or DEFAULT_MODEL
        model = MODEL_ALIASES.get(model, model).removeprefix("models/")
        url = f"{BASE_URL}/models/{model}:generateContent"
        if request.dry_run:
            return self.dry_run_result(request, url, payload)
        # A header, not ?key=, so the key cannot end up in logs or error messages.
        headers = {"x-goog-api-key": _io.api_key("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        raw = _http.submit_json(url, headers=headers, json=payload)
        files, urls = _io.save_media(response_images(raw), request, raw=raw)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))


def response_images(raw: Mapping[str, Any]) -> list[str]:
    """Extract final images as data URIs, or raise with Gemini's reason for sending none."""
    images: list[str] = []
    reasons: list[str] = []
    if block := (raw.get("promptFeedback") or {}).get("blockReason"):
        reasons.append(str(block))
    for candidate in raw.get("candidates") or []:
        reasons.append(str(candidate.get("finishReason") or ""))
        for part in (candidate.get("content") or {}).get("parts") or []:
            if part.get("thought"):
                continue  # drafts made while thinking, not results
            if inline := part.get("inlineData"):
                images.append(f"data:{inline.get('mimeType', '')};base64,{inline['data']}")
            elif text := part.get("text"):
                reasons.append(text.strip())
    if not images:
        reason = "; ".join(filter(None, reasons)) or f"no reason given. Answer: {_io.compact(raw)}"
        msg = f"Gemini returned no image: {reason}"
        raise BackendError(msg)
    return images
