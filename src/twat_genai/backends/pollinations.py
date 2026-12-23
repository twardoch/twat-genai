# this_file: src/twat_genai/backends/pollinations.py
"""Pollinations image requests use a paid GET and optional reference upload."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from twat_genai.backends import _http, _io
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult

BASE_URL = "https://gen.pollinations.ai/image"
UPLOAD_URL = "https://media.pollinations.ai/upload"
KEYS = ("POLLINATIONS_API_KEY", "POLLINATIONS_API_TOKEN", "POLLINATIONS_ENTER_API_KEY")
TIMEOUT = 180.0


class PollinationsBackend(Backend):
    """Text to image or editing with a single remote or local reference."""

    name = "pollinations"
    route = "api"
    operations = frozenset({"t2i", "i2i"})

    def models(self) -> list[dict[str, Any]]:
        """The catalogue is public, with optional account-specific information."""
        try:
            headers = {"Authorization": f"Bearer {_io.api_key(*KEYS)}"}
        except BackendError:
            headers = {}
        rows = _http.model_list(f"{BASE_URL}/models", headers=headers, timeout=TIMEOUT)
        return [
            _io.compact({**row, "id": row["name"]})
            for row in rows
            if isinstance(row, dict) and row.get("name") and "image" in (row.get("output_modalities") or [])
        ]

    def payload(self, request: MediaRequest) -> tuple[dict[str, Any], float]:
        """Validate query parameters before uploading a local reference."""
        _io.check_image_count(request, 1 if request.operation == "i2i" else 0)
        params = dict(request.params)
        timeout = _io.pop_number(params, "timeout", TIMEOUT)
        if timeout == 0:
            msg = "timeout must be greater than zero"
            raise BackendError(msg)
        size = params.pop("size", params.pop("dim", None))
        defaults = {"width": 1024, "height": 1024, "seed": -1, "enhance": False, "transparent": False}
        if unknown := params.keys() - defaults.keys() - {"negative_prompt", "safe", "quality"}:
            msg = f"Unknown generation option: {', '.join(sorted(unknown))}"
            raise BackendError(msg)
        params = defaults | {k: v for k, v in params.items() if v is not None}
        if size is None:
            size = (params["width"], params["height"])
        params["width"], params["height"] = _io.parse_size(size)
        for flag in ("enhance", "transparent", "safe"):
            if flag in params:
                if not isinstance(params[flag], bool):
                    msg = f"{flag} must be true or false"
                    raise BackendError(msg)
                params[flag] = str(params[flag]).lower()
        params["model"] = request.model or "flux"
        return params, timeout

    def generate(self, request: MediaRequest) -> MediaResult:
        """Upload local input once, then save the generated image."""
        params, timeout = self.payload(request)
        url = f"{BASE_URL}/{quote(request.prompt.strip(), safe='')}"
        upload = None
        if request.images:
            source = request.images[0]
            if _io.is_url(source):
                params["image"] = source
            else:
                upload = _io.image_file(source)
                params["image"] = f"<upload:{upload[0]}>"
        if request.dry_run:
            return self.dry_run_result(request, url, params)
        headers = {"Authorization": f"Bearer {_io.api_key(*KEYS)}"}
        if upload:
            info = _http.submit_json(UPLOAD_URL, headers=headers, files={"file": upload}, timeout=timeout)
            if not isinstance(link := info.get("url"), str) or not _io.is_url(link):
                msg = "Pollinations upload returned no media URL"
                raise BackendError(msg)
            params["image"] = link
        response = _http.submit("GET", url, headers=headers, params=params, timeout=timeout)
        try:
            raw, items = _io.read_answer(response)
        except BackendError as err:
            raise _http.submission_error(response, err) from err
        files, urls = _io.save_media(items, request, raw=raw)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))
