# this_file: src/twat_genai/backends/modelslab.py
"""ModelsLab image generation and queued-job lookup over its REST API."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Never, cast

from twat_genai.backends import _http, _io
from twat_genai.backends.base import FAILED_STATES, Backend, BackendError, MediaRequest, MediaResult, Operation

BASE_URL = "https://modelslab.com/api/v6"
MODEL_LIST_URL = "https://modelslab.com/api/v4/dreambooth/model_list"
DEFAULT_MODEL = "nanobanana-lite-pretrained"
DEFAULT_TIMEOUT = 300.0
RUNNING = ("processing", "queued", "pending", "")
MODELS = {
    "nanobanana-lite-pretrained": "NanoBanana Lite pretrained image model",
    "hidream-o1": "HiDream O1 image model",
}
MODEL_CATEGORIES = frozenset({"flux", "stable_diffusion", "stable_diffusion_xl", "image"})


def _urls(raw: Mapping[str, Any]) -> list[str]:
    """Read ModelsLab's preferred proxy links, then its regular output field."""
    for field in ("proxy_links", "output"):
        value = raw.get(field)
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        if isinstance(value, list) and (items := [str(item) for item in value if item]):
            return items
        if isinstance(value, Mapping):
            try:
                keys = sorted(value, key=int)
            except (TypeError, ValueError):
                keys = sorted(value, key=str)
            if items := [str(value[key]) for key in keys if value[key]]:
                return items
    return []


def _job_id(operation: Operation, request_id: object) -> str | None:
    """Make a ModelsLab request ID carry its operation for later lookup."""
    if request_id is None or not str(request_id).strip():
        return None
    return f"{operation}:{request_id}"


def _split_job_id(job_id: str) -> tuple[Operation, str]:
    """Parse the self-contained operation and provider request ID."""
    operation, separator, request_id = job_id.partition(":")
    if separator and operation in ("t2i", "i2i") and request_id:
        return cast("Operation", operation), request_id
    msg = "Invalid ModelsLab job ID; expected t2i:REQUEST_ID or i2i:REQUEST_ID"
    raise BackendError(msg)


class ModelsLabBackend(Backend):
    """Text-to-image and image-to-image generation through ModelsLab."""

    name = "modelslab"
    route = "api"
    operations = frozenset({"t2i", "i2i"})

    def models(self) -> list[dict[str, Any]]:
        """List fallback models, plus public image models when a key is available."""
        known = [{"id": model, "description": description} for model, description in MODELS.items()]
        if not os.environ.get("MODELSLAB_API_KEY", "").strip():
            return known
        key = _io.api_key("MODELSLAB_API_KEY")
        remote = _http.model_list(MODEL_LIST_URL, timeout=30.0, method="POST", json={"key": key})
        seen = set(MODELS)
        for item in remote:
            if not isinstance(item, Mapping) or item.get("model_category") not in MODEL_CATEGORIES:
                continue
            model = item.get("model_id")
            if isinstance(model, str) and model and model not in seen:
                known.append({"id": model, "description": item.get("description") or item.get("model_name") or ""})
                seen.add(model)
        return cast("list[dict[str, Any]]", _io.compact(known))

    def payload(self, request: MediaRequest, init_image: str | None = None) -> tuple[dict[str, Any], float]:
        """Build the provider body and return it with the polling timeout."""
        params = dict(request.params)
        timeout = _io.pop_number(params, "timeout", DEFAULT_TIMEOUT)
        size = params.pop("size", None)
        if size is None:
            size = params.pop("dim", None)
        width = params.pop("width", 512)
        height = params.pop("height", 512)
        width, height = _io.parse_size(size if size is not None else (width, height))
        model = request.model or DEFAULT_MODEL
        body = {
            "key": "<MODELSLAB_API_KEY>",
            "model_id": model,
            "prompt": request.prompt,
            "width": width,
            "height": height,
            "samples": 1,
            "num_inference_steps": params.pop("num_inference_steps", 30),
            "guidance_scale": params.pop("guidance_scale", 7.5),
            "safety_checker": params.pop("safety_checker", "no"),
        }
        if negative := params.pop("negative_prompt", "ugly, blurry, low quality"):
            body["negative_prompt"] = negative
        if (seed := params.pop("seed", None)) is not None:
            body["seed"] = seed
        if request.operation == "i2i":
            body["init_image"] = init_image or request.images[0]
            body["strength"] = params.pop("strength", 0.7)
        if params:
            msg = f"Unknown ModelsLab option: {', '.join(sorted(params))}"
            raise BackendError(msg)
        return body, timeout

    def generate(self, request: MediaRequest) -> MediaResult:
        """Submit once, poll a queued job, and save completed images."""
        _io.check_image_count(request, 1 if request.operation == "i2i" else 0)
        placeholder = "<upload>"
        if request.operation == "i2i":
            if _io.is_url(request.images[0]):
                placeholder = request.images[0]
            elif request.dry_run:
                _, data, mime = _io.image_file(request.images[0])
                placeholder = f"<upload {mime}, {len(data)} bytes>"
        payload, timeout = self.payload(request, placeholder)
        url = f"{BASE_URL}/images/{'img2img' if request.operation == 'i2i' else 'text2img'}"
        if request.dry_run:
            return self.dry_run_result(request, url, payload)

        key = _io.api_key("MODELSLAB_API_KEY")
        if request.model and request.model not in MODELS and not any(m["id"] == request.model for m in self.models()):
            msg = f"Unsupported model {request.model!r}. Run 'models modelslab' to list available models"
            raise BackendError(msg)
        payload["key"] = key
        if request.operation == "i2i" and not _io.is_url(request.images[0]):
            payload["init_image"] = self._upload(request.images[0], key)
        raw = _http.submit_json(url, headers={}, timeout=60.0, json=payload)
        status = str(raw.get("status") or "").lower()
        job_id = _job_id(request.operation, raw.get("id"))
        if status == "success":
            return self._finish(request, raw, job_id=job_id)
        if status in FAILED_STATES and not job_id:
            self._raise_failure(raw)
        if status not in RUNNING or job_id is None:
            reason = "Queued ModelsLab job has no request ID" if status in RUNNING else "Unexpected ModelsLab status"
            msg = f"{reason}: {_io.compact(raw)}\n{_http.MAYBE_ACCEPTED}"
            raise BackendError(msg)

        def delay() -> float:
            try:
                eta = float(raw.get("eta") or 5.0)
            except (TypeError, ValueError, OverflowError):
                return 5.0
            return min(max(2.0, eta), 15.0)

        try:
            with _io.recover(job_id):
                completed = _http.poll(
                    lambda: self._fetch(job_id, key, raw),
                    timeout=timeout,
                    interval=delay,
                )
        except BackendError as err:
            message = f"{err}\nJob: {job_id} — {_io.compact(raw)}"
            raise BackendError(message) from err
        if completed is None:
            safe_job_id = str(_io.compact(job_id, shorten=False))
            return MediaResult(self.name, request.operation, job_id=safe_job_id, raw=_io.compact(raw))
        return self._finish(request, completed, job_id=job_id)

    def query(self, job_id: str, *, output: Path | None = None, overwrite: bool = False) -> MediaResult:
        """Check one queued request once without resubmitting it."""
        operation, request_id = _split_job_id(job_id)
        key = _io.api_key("MODELSLAB_API_KEY")
        safe_request_id = str(_io.compact(request_id, shorten=False))
        request = MediaRequest(operation, f"modelslab-{safe_request_id}", output=output, overwrite=overwrite)
        _io.prepare_output(request)
        with _io.recover(job_id):
            latest: dict[str, Any] = {}
            raw = self._fetch(job_id, key, latest)
        if raw is None:
            safe_job_id = str(_io.compact(job_id, shorten=False))
            return MediaResult(self.name, operation, job_id=safe_job_id, raw=_io.compact(latest))
        return self._finish(request, raw, job_id=job_id)

    @staticmethod
    def _upload(source: str, key: str) -> str:
        """Upload one local image exactly once and return its hosted URL."""
        _, data, mime = _io.image_file(source)
        raw = _http.submit_json(
            f"{BASE_URL}/base64_to_url",
            headers={},
            timeout=60.0,
            json={"key": key, "base64_string": _io.make_data_uri(data, mime)},
        )
        if raw.get("status") == "success" and (items := _urls(raw)) and _io.is_url(items[0]):
            return items[0]
        ModelsLabBackend._raise_failure(raw, fallback="ModelsLab did not return an uploaded-image URL")

    @staticmethod
    def _fetch(job_id: str, key: str, latest: dict[str, Any]) -> dict[str, Any] | None:
        """Read a queued job once; processing states return None."""
        _, request_id = _split_job_id(job_id)
        raw = _http.get_json(
            f"{BASE_URL}/images/fetch",
            headers={},
            timeout=30.0,
            method="POST",
            job=True,
            json={"key": key, "request_id": request_id},
        )
        status = str(raw.get("status") or "").lower()
        if status == "success":
            # Only the successful reply can supply result links.
            evidence = {field: latest[field] for field in ("id", "message", "eta") if field in latest}
            return evidence | raw
        if status in RUNNING:
            latest.update(raw)
            return None
        ModelsLabBackend._raise_failure(raw)

    @staticmethod
    def _raise_failure(raw: Mapping[str, Any], fallback: str | None = None) -> Never:
        """Raise the provider's useful error without exposing credentials."""
        message = f"{fallback or 'ModelsLab failure'}: {_io.compact(raw)}"
        raise BackendError(message)

    def _finish(self, request: MediaRequest, raw: Mapping[str, Any], job_id: str | None = None) -> MediaResult:
        """Save all URLs from a successful provider response."""
        files, urls = _io.save_media(_urls(raw), request, job_id=job_id, raw=raw)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))
