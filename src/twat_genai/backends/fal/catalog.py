# this_file: src/twat_genai/backends/fal/catalog.py
"""Short names for fal endpoints, with the facts needed to build their payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from twat_genai.backends.base import BackendError, Operation

Kind = Literal["generate", "upscale", "expand", "inpaint"]
MANY_IMAGES = 16
GENFILL_ENDPOINT = "fal-ai/bria/genfill"


@dataclass(frozen=True)
class FalModel:
    """One endpoint and how to feed it."""

    endpoint: str
    operation: Operation
    kind: Kind = "generate"
    takes_prompt: bool = True
    max_side: int | None = None  # larger inputs are scaled down before upload
    max_images: int = 1


MODELS = {
    "flux-lora": FalModel("fal-ai/flux-lora", "t2i", max_images=0),
    "flux-lora-i2i": FalModel("fal-ai/flux-lora/image-to-image", "i2i"),
    "flux-lora-depth": FalModel("fal-ai/flux-lora-depth", "i2i"),
    "outpaint-bria": FalModel("fal-ai/bria/expand", "i2i", "expand"),
    "outpaint-flux": FalModel("fal-ai/flux-lora/inpainting", "i2i", "inpaint"),
    "upscale-aura": FalModel("fal-ai/aura-sr", "i2i", "upscale", takes_prompt=False, max_side=1024),
    "upscale-clarity": FalModel("fal-ai/clarity-upscaler", "i2i", "upscale", max_side=1024),
    "upscale-esrgan": FalModel("fal-ai/esrgan", "i2i", "upscale", takes_prompt=False, max_side=2048),
    "upscale-ideogram": FalModel("fal-ai/ideogram/upscale", "i2i", "upscale", max_side=1024),
    "upscale-recraft-creative": FalModel(
        "fal-ai/recraft/upscale/creative", "i2i", "upscale", takes_prompt=False, max_side=2048
    ),
    "upscale-recraft-crisp": FalModel(
        "fal-ai/recraft/upscale/crisp", "i2i", "upscale", takes_prompt=False, max_side=2048
    ),
}
DEFAULTS = {"t2i": "flux-lora", "i2i": "flux-lora-i2i"}


def find_model(name: str | None, operation: Operation) -> FalModel:
    """Resolve a short name, or pass a full endpoint ID (``owner/app…``) through."""
    name = (name or DEFAULTS[operation]).strip("/")
    if model := MODELS.get(name):
        if model.operation == operation:
            return model
    elif "/" in name:
        for model in MODELS.values():
            if model.endpoint == name and model.operation == operation:
                return model
        return FalModel(name, operation, max_images=0 if operation == "t2i" else MANY_IMAGES)
    known = ", ".join(key for key, model in MODELS.items() if model.operation == operation)
    msg = f"fal has no {operation} model {name!r}; use a full endpoint ID or one of: {known}"
    raise BackendError(msg)
