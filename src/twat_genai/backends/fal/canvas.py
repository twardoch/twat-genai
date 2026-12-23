# this_file: src/twat_genai/backends/fal/canvas.py
"""Pillow work for upscaling and outpainting: resize, canvas and masks, as PNG bytes."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from twat_genai.backends import _io
from twat_genai.backends.base import BackendError

MASK_INSET = 2  # let the model repaint the outermost pixels of the original
SEAM_INSIDE = 0.10  # share of the seam mask that covers the original


def open_image(data: bytes) -> Any:
    """Decode an image with Pillow."""
    pillow = _io.require_extra("PIL.Image", "fal")
    try:
        image = pillow.open(BytesIO(data))
        image.load()
    except (OSError, ValueError) as err:
        msg = f"Cannot decode the input image: {err}"
        raise BackendError(msg) from err
    return image


def _png(image: Any) -> bytes:
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def shrink(data: bytes, max_side: int) -> bytes | None:
    """Scale an image down to ``max_side``; None if it already fits."""
    image = open_image(data)
    if max(image.size) <= max_side:
        return None
    scale = max_side / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    if image.mode == "P":
        image = image.convert("RGBA")
    return _png(image.resize((width, height), _io.require_extra("PIL.Image", "fal").Resampling.LANCZOS))


def placement(size: tuple[int, int], canvas: tuple[int, int]) -> tuple[int, int]:
    """Centre an image on a larger canvas and return its top-left corner."""
    if size[0] > canvas[0] or size[1] > canvas[1]:
        msg = f"The image ({size[0]}x{size[1]}) is larger than the target size ({canvas[0]}x{canvas[1]})"
        raise BackendError(msg)
    return (canvas[0] - size[0]) // 2, (canvas[1] - size[1]) // 2


def inpaint_assets(data: bytes, canvas: tuple[int, int]) -> tuple[bytes, bytes]:
    """Return a canvas with the image centred, and a mask that is white where to paint.

    Transparent areas of the image are painted too.
    """
    pillow = _io.require_extra("PIL.Image", "fal")
    image = open_image(data).convert("RGBA")
    left, top = placement(image.size, canvas)
    alpha = image.getchannel("A")
    base = pillow.new("RGBA", canvas, (0, 0, 0, 0))
    base.paste(image, (left, top))
    inset = MASK_INSET if min(image.size) > 2 * MASK_INSET else 0
    keep = alpha.point(lambda value: 255 - value)
    keep = keep.crop((inset, inset, image.width - inset, image.height - inset))
    mask = pillow.new("L", canvas, 255)
    mask.paste(keep, (left + inset, top + inset))
    return _png(base), _png(mask)


def seam_mask(size: tuple[int, int], canvas: tuple[int, int], thickness: int) -> bytes:
    """Return a mask that is white along the edge of the centred original, black elsewhere."""
    pillow = _io.require_extra("PIL.Image", "fal")
    left, top = placement(size, canvas)
    inside = round(thickness * SEAM_INSIDE)
    outside = thickness - inside
    mask = pillow.new("L", canvas, 0)
    outer = (
        max(0, left - outside),
        max(0, top - outside),
        min(canvas[0], left + size[0] + outside),
        min(canvas[1], top + size[1] + outside),
    )
    mask.paste(255, outer)
    inner = (left + inside, top + inside, left + size[0] - inside, top + size[1] - inside)
    if inner[2] > inner[0] and inner[3] > inner[1]:
        mask.paste(0, inner)
    return _png(mask)
