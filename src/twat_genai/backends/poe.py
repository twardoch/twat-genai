# this_file: src/twat_genai/backends/poe.py
"""Poe image-to-video generation over its OpenAI-compatible REST API."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult

URL = "https://api.poe.com/v1/chat/completions"
VIDEO_BOT = "Wan-2.6-N"
PROMPT_BOT = "DeepSeek-V4.1-FlashT"
FALLBACK_PROMPT_BOT = "Gemma-4-31B"
DEFAULT_TIMEOUT = 900.0
VIDEO_LINK = re.compile(r"https?://[^\s<>\"\)\]]+")
VIDEO_SUFFIX = re.compile(r"\.(mp4|webm|mov)(?:\?|$)", re.IGNORECASE)
INSTRUCTION = (
    "Look at the attached image. Write a concise dynamic video scene to animate "
    "from this exact starting frame. Describe subject motion, camera motion and "
    "timing, preserving the subject's identity and design. Return only the video "
    "prompt, without headings, analysis or commentary."
)


class PoeBackend(Backend):
    """Animate one image, optionally enhancing the motion prompt first."""

    name = "poe"
    route = "api"
    operations = frozenset({"i2v"})

    def models(self) -> list[dict[str, Any]]:
        """List the video bot used by this backend."""
        return [{"id": VIDEO_BOT}]

    def payload(self, request: MediaRequest) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Build one chat completion body and return timeout and enhancement choice."""
        _io.check_image_count(request, 1)
        params = dict(request.params)
        timeout = _io.pop_number(params, "timeout", DEFAULT_TIMEOUT)
        enhance = params.pop("enhance", False)
        if timeout == 0:
            message = "timeout must be greater than zero"
            raise BackendError(message)
        if params:
            message = f"Unknown Poe parameter: {', '.join(sorted(params))}"
            raise BackendError(message)
        if not isinstance(enhance, bool):
            message = "enhance must be true or false"
            raise BackendError(message)
        source = request.images[0]
        image = "<input image data URI>" if request.dry_run and _io.is_url(source) else _io.data_uri(source)
        attachment = {"type": "image_url", "image_url": {"url": image}}
        model = request.model or VIDEO_BOT
        return _payload(request.prompt, model, attachment), timeout, enhance, attachment

    def generate(self, request: MediaRequest) -> MediaResult:
        """Submit an optional enhancement and one video job, then save its public URL."""
        payload, timeout, enhance, attachment = self.payload(request)
        if request.dry_run:
            if enhance:
                payload["messages"][0]["content"][0]["text"] = "<enhanced video prompt>"
            return self.dry_run_result(request, URL, payload)
        headers = {"Authorization": f"Bearer {_io.api_key('POE_API_KEY')}"}
        if enhance:
            instruction = f"{INSTRUCTION}\nEnhance this initial scene while preserving its intent:\n{request.prompt}"
            for bot in (PROMPT_BOT, FALLBACK_PROMPT_BOT):
                enhance_payload = _payload(instruction, bot, attachment)
                try:
                    prompt_raw = _http.submit_json(URL, headers=headers, timeout=timeout, json=enhance_payload)
                except _http.HTTPStatusError as error:
                    if bot == PROMPT_BOT and error.status_code in (400, 404, 422, 429):
                        continue
                    raise
                prompt = re.sub(r"\AThinking\.\.\.\s*\n(?:>[^\n]*\n)+\s*", "", _message(prompt_raw)).strip()
                if prompt:
                    break
            else:
                message = f"Poe returned an empty enhanced prompt: {_io.compact(prompt_raw)}"
                raise BackendError(message)
            payload = _payload(prompt, str(payload["model"]), attachment)
        raw = _http.submit_json(URL, headers=headers, timeout=timeout, json=payload)
        item = _video_url(_message(raw))
        files, urls = _io.save_media([item], request, raw=raw, verify_video=True)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))


def _payload(prompt: str, model: str, attachment: dict[str, Any]) -> dict[str, Any]:
    """Build one OpenAI-compatible multimodal chat request."""
    return {
        "model": model,
        "stream": False,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, attachment]}],
    }


def _message(raw: Mapping[str, Any]) -> str:
    """Extract the assistant text from one chat completion."""
    try:
        content = raw["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        pass
    else:
        if content is None or isinstance(content, str):
            return (content or "").strip()
    message = f"Poe returned an unreadable chat response: {_io.compact(raw)}\n{_http.MAYBE_ACCEPTED}"
    raise BackendError(message)


def _video_url(text: str) -> str:
    """Find the final video URL in Poe's response text."""
    for match in VIDEO_LINK.finditer(text):
        url = match.group()
        if VIDEO_SUFFIX.search(url) or re.match(r"https://[^/]+\.poecdn\.net/base/video/", url):
            return url
    safe = str(_io.compact(text, shorten=False))[:500]
    message = f"Poe returned no video link. Response: {safe}"
    raise BackendError(message)
