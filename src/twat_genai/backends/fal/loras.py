# this_file: src/twat_genai/backends/fal/loras.py
"""Turn a LoRA spec into fal's ``loras`` list and add trigger words to the prompt.

A spec is a phrase from the LoRA library, ``path[:scale]``, several of either separated
by ``;``, or a list of those and of ``{"path", "scale", "prompt"}`` objects.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

from twat_genai.backends.base import BackendError

LIBRARY_VARIABLE = "TWAT_GENAI_LORA_LIB"
BUNDLED_LIBRARY = Path(__file__).with_name("loras.json")

Library = Mapping[str, Sequence[Mapping[str, Any]]]


@dataclass(frozen=True)
class Lora:
    """One LoRA file with its strength and trigger words."""

    path: str
    scale: float = 1.0
    trigger: str = ""


def library_path() -> Path:
    """Choose the library: environment variable, then the twat data folder, then the bundled one."""
    if custom := os.environ.get(LIBRARY_VARIABLE):
        return Path(custom).expanduser()
    try:
        manager = import_module("twat_os.paths").PathManager.for_package("twat_genai", create_dirs=False)
    except ImportError:
        return BUNDLED_LIBRARY
    shared = Path(manager.genai.lora_dir) / "loras.json"
    return shared if shared.is_file() else BUNDLED_LIBRARY


def load_library() -> Library:
    """Read the library: a JSON object of phrase to ``[{"url", "scale"}]``."""
    path = library_path()
    try:
        library = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        msg = f"Cannot read LoRA library {path}: {err}"
        raise BackendError(msg) from err
    if not isinstance(library, dict):
        msg = f"LoRA library {path} must be a JSON object"
        raise BackendError(msg)
    return library


def parse_phrase(phrase: str, library: Library) -> list[Lora]:
    """Resolve a library phrase or ``path[:scale]``. URLs keep their own colons."""
    if records := library.get(phrase):
        return [Lora(record["url"], float(record.get("scale", 1.0)), phrase) for record in records]
    path, colon, scale = phrase.rpartition(":")
    if not colon or "/" in scale:
        return [Lora(phrase)]
    try:
        return [Lora(path.strip(), float(scale))]
    except ValueError:
        msg = f"Invalid LoRA scale in {phrase!r}; use path:0.8"
        raise BackendError(msg) from None


def parse_spec(spec: Any, library: Library) -> list[Lora]:
    """Flatten any supported spec into a list of LoRAs."""
    match spec:
        case None:
            return []
        case str() if spec.strip() in library:
            return parse_phrase(spec.strip(), library)
        case str():
            return [
                lora for phrase in spec.split(";") if phrase.strip() for lora in parse_phrase(phrase.strip(), library)
            ]
        case dict():
            return [Lora(str(spec["path"]), float(spec.get("scale", 1.0)), str(spec.get("prompt", "")))]
        case list() | tuple():
            return [lora for item in spec for lora in parse_spec(item, library)]
    msg = f"Unsupported LoRA spec: {spec!r}"
    raise BackendError(msg)


def apply_loras(spec: object, prompt: str) -> tuple[list[dict[str, Any]], str]:
    """Return fal's ``loras`` value and the prompt with each trigger prepended once."""
    if spec is None:
        return [], prompt
    try:
        loras = parse_spec(spec, load_library())
    except (KeyError, TypeError, ValueError) as err:
        msg = f"Malformed LoRA spec or library entry: {err!r}"
        raise BackendError(msg) from err
    triggers = dict.fromkeys(lora.trigger.strip().rstrip(",") for lora in loras if lora.trigger.strip())
    return [{"path": lora.path, "scale": lora.scale} for lora in loras], ", ".join([*triggers, prompt])
