# this_file: src/twat_genai/backends/quotio_grok.py
"""Grok image and video generation through the Quotio proxy."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from twat_genai.backends import _http, _io
from twat_genai.backends._quotio import TIMEOUT, QuotioImagesBackend, base_url
from twat_genai.backends.base import BackendError, MediaRequest, MediaResult, Operation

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


class QuotioGrokBackend(QuotioImagesBackend):
    """Generate or edit Grok images and videos through Quotio."""

    name = "quotio-grok"
    route = "api"
    operations = frozenset({"t2i", "i2i", "t2v", "i2v"})
    default_model = MODELS[0]
    model_ids = MODELS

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

    def _video_status(self, job_id: str) -> tuple[dict[str, Any], list[str]] | None:
        _, request_id = self._split_job_id(job_id)
        headers = {"Authorization": f"Bearer {_io.api_key('QUOTIO_API_KEY')}"}
        raw = _http.get_json(f"{base_url()}/videos/{request_id}", headers=headers, timeout=30.0)
        status = raw.get("status")
        if status == "done":
            video = raw.get("video")
            url = video.get("url") if isinstance(video, Mapping) else None
            if isinstance(url, str) and url:
                return raw, [url]
            msg = f"Quotio Grok job {job_id!r} finished without a video URL: {_io.compact(raw)}"
            raise BackendError(msg)
        if status == "failed":
            msg = f"Quotio Grok job {job_id!r} failed: {raw.get('error', 'unknown error')}"
            raise BackendError(msg)
        return None

    def _save_video(
        self, job_id: str, request: MediaRequest, completed: tuple[dict[str, Any], list[str]]
    ) -> MediaResult:
        raw, items = completed
        files, urls = _io.save_media(items, request, job_id=job_id, raw=raw)
        return MediaResult(self.name, request.operation, files, urls, raw=_io.compact(raw))

    def generate(self, request: MediaRequest) -> MediaResult:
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
            with _io.recover(job_id):
                completed = _http.poll(lambda: self._video_status(job_id), timeout=timeout, interval=POLL_INTERVAL)
        except BackendError as error:
            msg = f"Job {job_id}: {error}"
            raise BackendError(msg) from error
        if completed is None:
            return MediaResult(self.name, request.operation, job_id=job_id, raw=_io.compact(raw))
        return self._save_video(job_id, request, completed)

    def query(self, job_id: str, *, output: Path | None = None, overwrite: bool = False) -> MediaResult:
        operation, _ = self._split_job_id(job_id)
        with _io.recover(job_id):
            completed = self._video_status(job_id)
        if completed is None:
            return MediaResult(self.name, operation, job_id=job_id)
        request = MediaRequest(operation, "quotio grok video", output=output, overwrite=overwrite)
        return self._save_video(job_id, request, completed)
