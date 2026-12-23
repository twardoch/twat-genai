# this_file: src/twat_genai/backends/chutes.py
"""Chutes image and video endpoints. Each call blocks until the media is ready."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult, Operation

IMAGE_URL = "https://image.chutes.ai/generate"
IMAGE_TIMEOUT = 300.0
VIDEO_TIMEOUT = 7200.0


@dataclass(frozen=True)
class Chute:
    """One dedicated endpoint and the payload fields that take its input images."""

    url: str
    operation: Operation
    image_fields: tuple[str, ...] = ()
    takes_prompt: bool = True


CHUTES = {
    "hidream": Chute("https://chutes-hidream.chutes.ai/generate", "t2i"),
    "hidream-edit": Chute("https://chutes-hidream-edit.chutes.ai/generate", "i2i", ("image_b64",)),
    "rembg": Chute("https://desudesuka-rembg.chutes.ai/remove", "i2i", ("image_b64",), takes_prompt=False),
    "skyreels": Chute("https://kikakkz-skyreels-v2-14b-540p.chutes.ai/text2video", "t2v"),
    "skyreels-i2v": Chute("https://kikakkz-skyreels-v2-14b-540p.chutes.ai/image2video", "i2v", ("img_b64_first",)),
    "wan-flf2v": Chute(
        "https://kikakkz-wan2-1-14b-flf2v.chutes.ai/flf2video", "i2v", ("img_b64_first", "img_b64_last")
    ),
}


def pick_chute(request: MediaRequest) -> Chute:
    """Choose the endpoint for a request; two i2v images are the first and last frame."""
    if request.operation == "t2i" and request.model not in CHUTES:
        return Chute(IMAGE_URL, "t2i")  # the shared endpoint accepts any model name
    defaults = {
        "i2i": "hidream-edit",
        "t2v": "skyreels",
        "i2v": "wan-flf2v" if len(request.images) > 1 else "skyreels-i2v",
    }
    name = request.model or defaults[request.operation]
    chute = CHUTES.get(name)
    if chute is None or chute.operation != request.operation:
        known = ", ".join(key for key, value in CHUTES.items() if value.operation == request.operation)
        msg = f"Chutes has no {request.operation} model {name!r}; choose one of: {known}"
        raise BackendError(msg)
    return chute


class ChutesBackend(Backend):
    """Images and video. Params are endpoint fields, plus ``size`` for width and height."""

    name = "chutes"
    route = "api"
    operations = frozenset({"t2i", "i2i", "t2v", "i2v"})

    def models(self) -> list[dict[str, Any]]:
        """List dedicated endpoints. Text to image also takes any Chutes image model name."""
        return [{"id": name, "operations": [chute.operation]} for name, chute in CHUTES.items()]

    def payload(self, request: MediaRequest, chute: Chute) -> dict[str, Any]:
        """Build the request body."""
        fields = chute.image_fields
        _io.check_image_count(request, len(fields))
        if len(request.images) < len(fields):
            msg = f"This Chutes model needs {len(fields)} images: the first and the last frame"
            raise BackendError(msg)
        params = dict(request.params)
        if (size := params.pop("size", None)) is not None:
            params["width"], params["height"] = _io.parse_size(size)
        payload: dict[str, Any] = {"prompt": request.prompt} if chute.takes_prompt else {}
        if chute.url == IMAGE_URL and request.model:
            payload["model"] = request.model
        payload |= {name: _io.to_base64(image) for name, image in zip(fields, request.images, strict=True)}
        return payload | params

    def generate(self, request: MediaRequest) -> MediaResult:
        """Run one endpoint and save what it returns, whether JSON or raw media."""
        chute = pick_chute(request)
        payload = self.payload(request, chute)
        if request.dry_run:
            return self.dry_run_result(request, chute.url, payload)
        headers = {"Authorization": f"Bearer {_io.api_key('CHUTES_API_KEY', 'CHUTES_API_TOKEN')}"}
        timeout = VIDEO_TIMEOUT if request.operation.endswith("v") else IMAGE_TIMEOUT
        response = _http.post(chute.url, headers=headers, timeout=timeout, json=payload)
        raw: dict[str, Any] = {}
        items: list[str] | list[bytes]
        if response.headers.get("content-type", "").startswith("application/json"):
            raw = _http.parse_json(response)
            items = _io.media_items(raw)
        else:
            items = [response.content]
        files, urls = _io.save_media(items, request)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))
