# this_file: src/twat_genai/backends/arliai.py
"""ArliAI text-to-image and image-to-image generation over its SDAPI."""

from __future__ import annotations

from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult

BASE_URL = "https://api.arliai.com"
DEFAULT_TIMEOUT = 180.0
DRY_RUN_MODEL = "<first ArliAI checkpoint>"
DEFAULTS: dict[str, Any] = {
    "negative_prompt": "ugly, blurry, low quality",
    "steps": 30,
    "sampler_name": "DPM++ 2M Karras",
    "width": 1024,
    "height": 1024,
    "seed": -1,
    "cfg_scale": 7.0,
}


class ArliAIBackend(Backend):
    """ArliAI SDAPI image generation using one optional input image."""

    name = "arliai"
    route = "api"
    operations = frozenset({"t2i", "i2i"})

    @staticmethod
    def _headers() -> dict[str, str]:
        return {"Authorization": f"Bearer {_io.api_key('ARLIAI_API_KEY', 'ARLIAI_API_TOKEN')}"}

    def models(self) -> list[dict[str, Any]]:
        """Fetch and normalize the current ArliAI checkpoint list."""
        headers = self._headers()
        try:
            models = _http.model_list(f"{BASE_URL}/sdapi/v1/sd-models", headers=headers)
        except BackendError as error:
            if isinstance(error, _http.HTTPStatusError) and error.status_code in (401, 403):
                raise
            models = _http.model_list(f"{BASE_URL}/v1/models/image-models", headers=headers)
        normalized = []
        for model in models:
            item = dict(_io.compact(model)) if isinstance(model, dict) else {"id": str(_io.compact(model))}
            item["id"] = item.get("id") or item.get("title") or item.get("model_name")
            if item["id"]:
                normalized.append(item)
        return normalized

    def payload(self, request: MediaRequest, model: str) -> tuple[dict[str, Any], float]:
        """Build one SDAPI body and return it with the request timeout."""
        _io.check_image_count(request, 1 if request.operation == "i2i" else 0)
        params = dict(request.params)
        timeout = _io.pop_number(params, "timeout", DEFAULT_TIMEOUT)
        if timeout == 0:
            message = "timeout must be greater than zero"
            raise BackendError(message)
        dim = params.pop("dim", None)
        size = params.pop("size", None)
        if dim is not None and size is not None:
            message = "Use either size or dim for ArliAI, not both"
            raise BackendError(message)
        allowed = set(DEFAULTS) | ({"denoising_strength"} if request.operation == "i2i" else set())
        unknown = set(params) - allowed
        if unknown:
            message = f"Unknown ArliAI parameter: {', '.join(sorted(unknown))}"
            raise BackendError(message)
        settings = DEFAULTS | params
        if request.operation == "i2i":
            settings.setdefault("denoising_strength", 0.75)
            settings["negative_prompt"] = params.get("negative_prompt", "ugly, blurry, low quality, text, watermark")
        dimension = size if size is not None else dim
        if dimension is not None:
            settings["width"], settings["height"] = _io.parse_size(dimension)
        payload = {"prompt": request.prompt, "sd_model_checkpoint": model, **settings}
        if request.operation == "i2i":
            source = request.images[0]
            encoded = "<base64 input image>" if request.dry_run and _io.is_url(source) else _io.to_base64(source)
            payload["init_images"] = [encoded]
        return payload, timeout

    def generate(self, request: MediaRequest) -> MediaResult:
        """Submit once and save the returned images."""
        model = request.model or (DRY_RUN_MODEL if request.dry_run else self._default_model())
        payload, timeout = self.payload(request, model)
        endpoint = "img2img" if request.operation == "i2i" else "txt2img"
        url = f"{BASE_URL}/sdapi/v1/{endpoint}"
        if request.dry_run:
            return self.dry_run_result(request, url, payload)
        raw = _http.submit_json(url, headers=self._headers(), timeout=timeout, json=payload)
        encoded = raw.get("images")
        images = []
        if isinstance(encoded, list):
            images = [f"data:image/png;base64,{image}" for image in encoded if isinstance(image, str) and image]
        files, urls = _io.save_media(images, request, raw=raw)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))

    def _default_model(self) -> str:
        models = self.models()
        if not models:
            message = "ArliAI returned no model checkpoint; pass model explicitly"
            raise BackendError(message)
        return str(models[0]["id"])
