# this_file: src/twat_genai/backends/fal/backend.py
"""The fal backend: build payloads, run jobs, save results."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from twat_genai.backends import _io
from twat_genai.backends._secrets import redact
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult
from twat_genai.backends.fal import canvas, jobs
from twat_genai.backends.fal.catalog import GENFILL_ENDPOINT, MODELS, FalModel, find_model
from twat_genai.backends.fal.loras import apply_loras
from twat_genai.prompts import expand_prompts

DEFAULT_TIMEOUT = 900.0
Upload = Callable[[bytes, str], str]


def _placeholder(data: bytes, mime: str) -> str:
    """Stand in for an upload during a dry run."""
    return f"<upload {mime}, {len(data)} bytes>"


def _prompts(text: str, *, expand: bool) -> list[str]:
    if not expand:
        return [text]
    try:
        prompts = expand_prompts(text)
    except ValueError as err:
        raise BackendError(str(err)) from err
    if not prompts:
        msg = "The prompt expands to nothing"
        raise BackendError(msg)
    return prompts


def _image_size(value: Any) -> Any:
    """Pass fal's preset names through; turn anything else into width and height."""
    if isinstance(value, str) and not value[:1].isdigit():
        return value
    width, height = _io.parse_size(value)
    return {"width": width, "height": height}


class FalBackend(Backend):
    """fal.ai images: FLUX with LoRAs, depth control, upscaling and outpainting.

    Params handled here; all others go to the endpoint unchanged:

    - ``lora``: a LoRA spec, see `loras`.
    - ``expand``: True turns ``;`` and ``{a,b}`` in the prompt into one paid job each.
    - ``size``: ``WxH``, a ratio, or a fal preset; the target canvas when outpainting.
    - ``border``: with ``outpaint-bria``, percent of the short side to repaint along the
      seam. This is a second paid job.
    - ``wait`` (True) and ``timeout`` (seconds): when to return a ``job_id`` instead.
    """

    name = "fal"
    route = "api"
    operations = frozenset({"t2i", "i2i"})

    def models(self) -> list[dict[str, Any]]:
        """List short names. Any full endpoint ID works as a model too."""
        return [
            {"id": name, "endpoint": model.endpoint, "operations": [model.operation]} for name, model in MODELS.items()
        ]

    def generate(self, request: MediaRequest) -> MediaResult:
        """Submit one job per prompt, wait for them and save the images."""
        params = dict(request.params)
        wait, timeout = params.pop("wait", True), _io.pop_number(params, "timeout", DEFAULT_TIMEOUT)
        prompts = _prompts(request.prompt, expand=bool(params.pop("expand", False)))
        model = find_model(request.model, request.operation)
        border = _io.pop_number(params, "border", 0) if model.kind == "expand" else 0.0
        if border and not wait:
            msg = "border needs wait: the seam is repainted by a second job after the first finishes"
            raise BackendError(msg)
        _io.check_image_count(request, model.max_images)
        lora = params.pop("lora", None)
        spelled = [apply_loras(lora, prompt) for prompt in prompts]  # may fail, so before any upload
        if not request.dry_run:
            jobs.auth_headers()
        shared = self._inputs(request, model, params, _placeholder if request.dry_run else jobs.upload)
        payloads = [
            ({"prompt": prompt} if model.takes_prompt else {}) | ({"loras": loras} if loras else {}) | shared
            for loras, prompt in spelled
        ]
        payload = payloads if len(payloads) > 1 else payloads[0]
        if request.dry_run:
            url = f"{jobs.QUEUE_URL}/{model.endpoint}"
            return self.dry_run_result(request, url, payload)

        with _io.recover() as recovery:
            job_ids = jobs.submit_all(request.operation, model.endpoint, payloads, recovery)
            logger.info(redact(f"fal jobs: {', '.join(job_ids)}"))
            raw = _io.compact({"job_ids": job_ids, "endpoint": model.endpoint, "payload": payload})
            if not wait:
                return MediaResult(self.name, request.operation, job_id=",".join(job_ids), raw=raw)
            collected = jobs.collect(job_ids, timeout, recovery)
            if border > 0:
                texts = dict(zip(job_ids, (prompt for _, prompt in spelled), strict=True))
                collected = self._blend_seams(shared, collected, texts, border, timeout, raw, recovery)
            return self._finish(request, collected, raw, recovery)

    def query(self, job_id: str, *, output: Path | None = None, overwrite: bool = False) -> MediaResult:
        """Check each job once and save the finished results without submitting anything."""
        parts = [jobs.split_id(item) for item in job_id.split(",")]
        operation, endpoint, request_id = parts[0]
        if any(op != operation for op, _, _ in parts):
            msg = "Query fal jobs for one operation at a time"
            raise BackendError(msg)
        request = MediaRequest(operation, f"fal-{request_id}", output=output, overwrite=overwrite)
        _io.prepare_output(request)
        job_ids = [f"{op}:{model}/{rid}" for op, model, rid in parts]
        with _io.recover(*job_ids) as recovery:
            collected = jobs.collect(job_ids, None, recovery)
            return self._finish(request, collected, _io.compact({"job_ids": job_ids, "endpoint": endpoint}), recovery)

    def _inputs(self, request: MediaRequest, model: FalModel, params: dict[str, Any], upload: Upload) -> dict[str, Any]:
        """Build the payload fields that all prompts share, uploading local images."""
        size = params.pop("size", None)
        if model.kind in ("expand", "inpaint"):
            if size is None:
                msg = "Outpainting needs size, the target canvas such as 1536x1024"
                raise BackendError(msg)
            return self._outpaint_inputs(request.images[0], model, _io.parse_size(size), upload) | params
        fields: dict[str, Any] = {} if size is None else {"image_size": _image_size(size)}
        urls = [self._host(source, model.max_side, upload) for source in request.images]
        if urls:
            fields |= {"image_url": urls[0]} if len(urls) == 1 else {"image_urls": urls}
        return fields | params

    @staticmethod
    def _host(source: str, max_side: int | None, upload: Upload) -> str:
        """Return a URL fal can read: the source itself if remote and small enough, else an upload."""
        if _io.is_url(source) and max_side is None:
            return source
        data, mime = _io.read_media(source)
        if max_side is not None and (smaller := canvas.shrink(data, max_side)):
            return upload(smaller, "image/png")
        return source if _io.is_url(source) else upload(data, mime)

    @staticmethod
    def _outpaint_inputs(source: str, model: FalModel, target: tuple[int, int], upload: Upload) -> dict[str, Any]:
        data, mime = _io.read_media(source)
        if model.kind == "inpaint":
            image, mask = canvas.inpaint_assets(data, target)
            return {
                "image_url": upload(image, "image/png"),
                "mask_url": upload(mask, "image/png"),
                "image_size": {"width": target[0], "height": target[1]},
            }
        size = canvas.open_image(data).size
        location = canvas.placement(size, target)
        return {
            "image_url": source if _io.is_url(source) else upload(data, mime),
            "canvas_size": list(target),
            "original_image_size": list(size),
            "original_image_location": list(location),
        }

    def _blend_seams(
        self,
        shared: dict[str, Any],
        collected: jobs.Collected,
        texts: dict[str, str],
        border: float,
        timeout: float,
        raw: dict[str, Any],
        recovery: _io.Recovery,
    ) -> jobs.Collected:
        """Repaint the seam of each finished outpaint; keep the plain outpaint if that fails."""
        size, target = tuple(shared["original_image_size"]), tuple(shared["canvas_size"])
        thickness = round(min(target) * border / 100)
        if thickness <= 0 or not collected.done:
            return collected
        for job_id, output in collected.done.items():
            try:
                mask_url = jobs.upload(canvas.seam_mask(size, target, thickness), "image/png")
                image_url = _io.media_items(output)[0]
                payload = {"prompt": texts[job_id], "image_url": image_url, "mask_url": mask_url}
                seam_id = jobs.submit("i2i", GENFILL_ENDPOINT, payload)
                recovery.job_ids.append(seam_id)
                seam = {"job_id": seam_id, "endpoint": GENFILL_ENDPOINT, "payload": payload}
                raw.setdefault("seams", []).append(_io.compact(seam))
                second = jobs.collect([seam_id], timeout, recovery)
            except (BackendError, IndexError) as err:
                logger.warning(redact(f"Seam blending did not finish; keeping the plain outpaint: {err}"))
                continue
            for failed_id, failure in second.failed.items():
                logger.warning(redact(f"Seam job {failed_id} failed; keeping the plain outpaint: {failure}"))
            collected.running += second.running
            for blended in second.done.values():
                collected.done[job_id] = blended
        return collected

    def _finish(
        self, request: MediaRequest, collected: jobs.Collected, raw: dict[str, Any], recovery: _io.Recovery
    ) -> MediaResult:
        """Save everything that finished before reporting what did not."""
        everything = ",".join([*collected.done, *collected.running, *collected.failed])
        files: tuple[Any, ...] = ()
        urls: tuple[str, ...] = ()
        if collected.done:
            raw = self._raw(collected) | raw
            items: list[str] = []
            for job_id, answer in collected.done.items():
                if media := _io.media_items(answer):
                    items.extend(media)
                else:
                    msg = f"The provider returned no media. Answer: {_io.compact(answer)}"
                    collected.failed[job_id] = BackendError(msg)
            if items:
                files, urls = _io.save_media(items, request, job_id=everything, raw=raw, recovery=recovery)
        self._raise_failures(collected, files)
        running = ",".join(collected.running) or None
        return MediaResult(self.name, request.operation, files, urls, job_id=running, raw=raw)

    @staticmethod
    def _raise_failures(collected: jobs.Collected, files: tuple[Any, ...]) -> None:
        if not collected.failed:
            return
        facts = [f"fal job {job_id}: {err}" for job_id, err in collected.failed.items()]
        facts += [f"Saved: {', '.join(map(str, files))}"] if files else []
        if collected.running:
            facts.append(f"Other jobs, fetch with query: {','.join(collected.running)}")
        raise BackendError("\n".join(facts))

    @staticmethod
    def _raw(collected: jobs.Collected) -> dict[str, Any]:
        outputs = [_io.compact(output) for output in collected.done.values()]
        return outputs[0] if len(outputs) == 1 else {"results": outputs} if outputs else {}
