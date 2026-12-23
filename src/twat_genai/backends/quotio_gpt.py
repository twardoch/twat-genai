# this_file: src/twat_genai/backends/quotio_gpt.py
"""GPT image generation through the Quotio proxy."""

from __future__ import annotations

from twat_genai.backends._quotio import QuotioImagesBackend


class QuotioGPTBackend(QuotioImagesBackend):
    """Generate and edit GPT images through Quotio."""

    name = "quotio-gpt"
    route = "api"
    operations = frozenset({"t2i", "i2i"})
    default_model = "gpt-image-2"
    model_ids = (default_model, "gpt-image-2.5-sunburst", "gpt-image-2.5-flare")
