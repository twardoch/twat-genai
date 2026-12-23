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


RELIGHT_MODELS = {
    "nano": "gemini-3.1-flash-image",
    "flash25": "gemini-2.5-flash-image",
    "pro3": "gemini-3-pro-image-preview",
    "flash31": "gemini-3.1-flash-image",
}
RELIGHT_PROMPT = (
    "Create a new image of the person in Image 1. Preserve their identity, body pose, "
    "expression, face, hairstyle and position. Show the hands fully. Give them smooth, "
    "wrinkle-free light gray clothing. Transfer only the lighting direction, color "
    "temperature and ambient mood from Image 2. Keep the background pure white. "
    "Do not reproduce the reference person or scene."
)


RELIGHT_LABELS = (
    "Image 1: subject whose identity and pose must be preserved",
    "Image 2: lighting and color reference only",
)


def _relight_config(params: dict[str, Any], model: str) -> None:
    """Apply the two-image transfer defaults only for explicit relighting."""
    quality = str(params.pop("quality", params.pop("image_size", "4K"))).upper()
    thinking = str(params.pop("thinking", params.pop("thinking_level", "MINIMAL"))).upper()
    if quality not in ("1K", "2K", "4K"):
        msg = "Relight quality must be 1K, 2K or 4K"
        raise BackendError(msg)
    if thinking not in ("MINIMAL", "HIGH"):
        msg = "Relight thinking must be MINIMAL or HIGH"
        raise BackendError(msg)
    params["image_size"] = quality
    params["aspect_ratio"] = params.pop("aspect", params.get("aspect_ratio", "9:16"))
    if model == RELIGHT_MODELS["flash31"]:
        params["thinking_level"] = thinking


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

    def payload(self, request: MediaRequest, model: str) -> dict[str, Any]:
        """Label the subject and lighting reference only in relight mode."""
        params = dict(request.params)
        relight = params.pop("relight", False)
        if relight:
            if request.operation != "i2i" or len(request.images) != 2:
                msg = "Gemini relight requires i2i with two images: subject and lighting reference"
                raise BackendError(msg)
            _relight_config(params, model)
        image_config = {
            "aspectRatio": params.pop("aspect_ratio", None),
            "imageSize": str(params.pop("image_size", None) or "").upper() or None,
        }
        config: dict[str, Any] = {"responseModalities": ["IMAGE", "TEXT"]}
        if image_config := {key: value for key, value in image_config.items() if value}:
            config["imageConfig"] = image_config
        if thinking := params.pop("thinking_level", None):
            config["thinkingConfig"] = {"thinkingLevel": thinking}
        prompt = {"text": request.prompt}
        parts: list[dict[str, Any]] = [] if relight else [prompt]
        for index, source in enumerate(request.images):
            if relight:
                parts.append({"text": RELIGHT_LABELS[index]})
            if request.dry_run and _io.is_url(source):
                parts.append({"inlineData": {"data": f"<download:{source}>"}})
                continue
            _, data, mime = _io.image_file(source)
            parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}})
        if relight:
            parts.append(prompt)
        return {"contents": [{"role": "user", "parts": parts}], "generationConfig": {**config, **params}}

    def generate(self, request: MediaRequest) -> MediaResult:
        """Generate or edit an image and save it."""
        if request.operation == "t2i":
            _io.check_image_count(request, 0)
        relight = request.params.get("relight", False)
        if not isinstance(relight, bool):
            msg = "relight must be true or false"
            raise BackendError(msg)
        aliases = RELIGHT_MODELS if relight else MODEL_ALIASES
        model = request.model or ("flash31" if relight else DEFAULT_MODEL)
        model = aliases.get(model, model).removeprefix("models/")
        payload = self.payload(request, model)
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
