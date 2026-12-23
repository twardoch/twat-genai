# this_file: src/twat_genai/backends/quotio_grok.py
"""Grok image and video generation through the Quotio proxy."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from twat_genai.backends import _http, _io
from twat_genai.backends._quotio import TIMEOUT, QuotioImagesBackend, base_url
from twat_genai.backends.base import FAILED_STATES, BackendError, MediaRequest, MediaResult, Operation

POLL_TIMEOUT = 1200.0
POLL_INTERVAL = 2.5
REQUEST_ID = re.compile(r"[A-Za-z0-9_-]+")
MODELS = (
    "grok-imagine-image",
    "grok-imagine-image-2.0",
    "grok-imagine-image-quality",
    "grok-imagine-video",
    "grok-imagine-video-1.5-preview",
    "grok-imagine-video-1.5",
    "grok-imagine-video-1.5-lite",
)


def _model_operations(model: str) -> list[Operation]:
    """Use the proxy's video naming convention for custom model IDs too."""
    return ["t2v", "i2v"] if "video" in model.lower() else ["t2i", "i2i"]


class QuotioGrokBackend(QuotioImagesBackend):
    """Generate or edit Grok images and videos through Quotio."""

    name = "quotio-grok"
    route = "api"
    operations = frozenset({"t2i", "i2i", "t2v", "i2v"})
    default_model = MODELS[0]
    model_ids = MODELS

    def models(self) -> list[dict[str, Any]]:
        return [{"id": model, "operations": _model_operations(model)} for model in self.model_ids]

    def video_payload(self, request: MediaRequest) -> tuple[dict[str, Any], float]:
        """Build a Grok video payload and remove local polling controls."""
        params = dict(request.params)
        timeout = _io.pop_number(params, "timeout", POLL_TIMEOUT)
        n = params.pop("n", 1)
        if n != 1:
            msg = "Quotio Grok video supports n=1; make separate calls for separate paid jobs"
            raise BackendError(msg)
        dim = params.pop("dim", None)
        size = params.pop("size", None)
        if size := dim or size:
            params["aspect_ratio"] = self._aspect_ratio(size)
        if unknown := params.keys() - {"duration", "aspect_ratio"}:
            msg = f"Unknown Grok video option: {', '.join(sorted(unknown))}"
            raise BackendError(msg)
        payload = {"model": request.model or "grok-imagine-video", "prompt": request.prompt, **params}
        if request.images:
            source = request.images[0]
            image_url = source if request.dry_run and _io.is_url(source) else _io.data_uri(source)
            payload["image"] = {"url": image_url}
        return payload, timeout

    @staticmethod
    def _aspect_ratio(size: object) -> str:
        if isinstance(size, str) and ":" in size:
            _io.parse_size(size)
            return size
        width, height = _io.parse_size(cast("str | tuple[int, int]", size))
        divisor = math.gcd(width, height)
        return f"{width // divisor}:{height // divisor}"

    @staticmethod
    def _split_job_id(job_id: str) -> tuple[Operation, str]:
        operation, separator, request_id = job_id.partition(":")
        if separator != ":" or operation not in ("t2v", "i2v") or not REQUEST_ID.fullmatch(request_id):
            msg = "Invalid Quotio Grok job ID; expected t2v:REQUEST_ID or i2v:REQUEST_ID"
            raise BackendError(msg)
        return cast("Operation", operation), request_id

    @staticmethod
    def _job_id(operation: Operation, request_id: object) -> str:
        if not isinstance(request_id, str):
            msg = "Quotio Grok returned a non-string request_id"
            raise BackendError(msg)
        job_id = f"{operation}:{request_id}"
        QuotioGrokBackend._split_job_id(job_id)
        return job_id

    @staticmethod
    def _video_status(job_id: str, raw: Mapping[str, Any]) -> str | None:
        status = str(raw.get("status") or "").lower()
        if status in FAILED_STATES:
            msg = f"Quotio Grok job {job_id!r} {status}: {_io.compact(raw)}"
            raise BackendError(msg)
        if status != "done":
            return None
        video = raw.get("video")
        url = video.get("url") if isinstance(video, Mapping) else None
        if isinstance(url, str) and url:
            return url
        msg = f"Quotio Grok job {job_id!r} finished without a video URL: {_io.compact(raw)}"
        raise BackendError(msg)

    def _collect(
        self, job_id: str, request: MediaRequest, latest: dict[str, Any], timeout: float | None = None
    ) -> MediaResult:
        _, request_id = self._split_job_id(job_id)
        headers = {"Authorization": f"Bearer {_io.api_key('QUOTIO_API_KEY')}"}

        def check() -> str | None:
            raw = _http.get_json(f"{base_url()}/videos/{request_id}", headers=headers, timeout=30.0, job=True)
            latest.update(raw)
            return self._video_status(job_id, raw)

        with _io.recover(job_id):
            if timeout is None:
                url = check()
            elif not (url := self._video_status(job_id, latest)):
                _http.sleep(POLL_INTERVAL)
                url = _http.poll(check, timeout=timeout - POLL_INTERVAL, interval=POLL_INTERVAL)
        if url is None:
            return MediaResult(
                self.name, request.operation, job_id=_io.compact(job_id, shorten=False), raw=_io.compact(latest)
            )
        files, urls = _io.save_media([url], request, job_id=job_id, raw=latest)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(latest))

    def generate(self, request: MediaRequest) -> MediaResult:
        if request.model and request.operation not in _model_operations(request.model):
            msg = f"Quotio Grok model {request.model!r} does not support {request.operation}"
            raise BackendError(msg)
        if not request.operation.endswith("v"):
            return super().generate(request)
        _io.check_image_count(request, 0 if request.operation == "t2v" else 1)
        payload, timeout = self.video_payload(request)
        url = f"{base_url()}/videos/generations"
        if request.dry_run:
            return self.dry_run_result(request, url, payload)
        headers = {"Authorization": f"Bearer {_io.api_key('QUOTIO_API_KEY')}"}
        raw = _http.submit_json(url, headers=headers, timeout=TIMEOUT, json=payload)
        request_id = raw.get("request_id")
        try:
            job_id = self._job_id(request.operation, request_id)
        except BackendError as error:
            msg = f"Quotio Grok returned an unsafe request_id: {_io.compact(raw)}\n{_http.MAYBE_ACCEPTED}"
            raise BackendError(msg) from error
        try:
            return self._collect(job_id, request, raw, timeout)
        except BackendError as error:
            if job_id in str(error):
                raise
            msg = f"Job {job_id}: {error}"
            raise BackendError(msg) from error

    def query(self, job_id: str, *, output: Path | None = None, overwrite: bool = False) -> MediaResult:
        operation, request_id = self._split_job_id(job_id)
        # Slugging folds case and punctuation and can discard long IDs entirely.
        tag = hashlib.sha256(request_id.encode()).hexdigest()[:16]
        request = MediaRequest(operation, f"quotio-grok-{tag}-{request_id}", output=output, overwrite=overwrite)
        return self._collect(job_id, request, {})
