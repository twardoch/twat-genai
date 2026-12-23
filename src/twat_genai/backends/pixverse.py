# this_file: src/twat_genai/backends/pixverse.py
"""PixVerse capabilities, idempotent creation and task status."""

import math
import uuid
from pathlib import Path
from typing import Any

from twat_genai.backends import _http
from twat_genai.backends._io import check_image_count
from twat_genai.backends._mcp import CLIBackend, Data, run
from twat_genai.backends._secrets import compact, is_url
from twat_genai.backends.base import BackendError, MediaRequest, Operation


def _find(data: Any, keys: set[str]) -> list[str]:
    values: list[str] = []
    if isinstance(data, dict):
        for key, item in data.items():
            if key in keys:
                entries = item if isinstance(item, list) else [item]
                values.extend(str(entry) for entry in entries if isinstance(entry, (str, int)))
            if key not in {"input", "inputs", "parameters"}:
                values.extend(_find(item, keys))
    elif isinstance(data, list):
        for item in data:
            values.extend(_find(item, keys))
    return list(dict.fromkeys(values))


class PixverseBackend(CLIBackend):
    name = exe = "pixverse"

    def models(self) -> list[Data]:
        data = run([self.exe, "--json", "capabilities", "create"])
        ids = _find(data, {"models", "model", "model_id", "id", "default_model"})
        return [{"id": model} for model in compact(ids)]

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        image = request.operation.endswith("i")
        mode = params.pop("mode", "image" if image else "video")
        if (image and mode != "image") or (
            not image and mode not in {"video", "transition", "extend", "modify", "upscale", "reference"}
        ):
            msg = f"Unknown PixVerse mode for {request.operation}: {mode}"
            raise BackendError(msg)
        refs: Data = {}
        if mode == "transition" and len(request.images) < 2:
            msg = "transition requires at least two images"
            raise BackendError(msg)
        if mode in {"extend", "modify", "upscale"} and not params.get("video"):
            msg = f"{mode} requires video"
            raise BackendError(msg)
        if request.images:
            if mode == "video":
                check_image_count(request, 1)
                refs["image"] = request.images[0]
            else:
                refs["images"] = list(request.images)
        inputs = {**refs, **{key.replace("-", "_"): value for key, value in params.items()}}
        if mode != "upscale":
            inputs["prompt"] = request.prompt
        if inputs.keys() & {"json", "idempotency_key", "model", "no_wait"}:
            msg = "Reserved PixVerse option"
            raise BackendError(msg)
        model = request.model
        fields: Data = {}
        if not request.dry_run:
            capability = run([self.exe, "--json", "capabilities", "create", mode, *(["-m", model] if model else [])])[
                "capability"
            ]
            model = model or capability.get("default_model")
            fields = capability["parameters"]
            if unknown := inputs.keys() - fields.keys():
                msg = f"Unknown PixVerse options: {sorted(unknown)}"
                raise BackendError(msg)
            for key, spec in fields.items():
                if spec.get("required") and key not in inputs:
                    msg = f"Missing required option: {key}"
                    raise BackendError(msg)
                if (
                    key in inputs
                    and spec.get("enum")
                    and inputs[key] not in spec["enum"]
                    and spec.get("on_invalid") != "adjust"
                ):
                    msg = f"{key} must be one of {spec['enum']}"
                    raise BackendError(msg)
        args = [self.exe, "--json", "create", mode, *(["-m", model] if model else [])]
        for key, value in inputs.items():
            flag = fields[key]["flag"].split()[0] if fields else "--" + key.replace("_", "-")
            if isinstance(value, bool):
                args.append(flag if value else "--no-" + flag.removeprefix("--"))
            else:
                args.extend([flag, *(map(str, value) if isinstance(value, list) else [str(value)])])
        if not request.dry_run:
            balance = run([self.exe, "--json", "account", "info"]).get("credits", {}).get("total")
            if balance is not None and not 0 < float(balance) < math.inf:
                msg = "No PixVerse credits available"
                raise BackendError(msg)
        # Poll separately so an interrupted wait always has a task ID.
        return [
            *args,
            "--idempotency-key",
            str(uuid.uuid4()),
            "--timeout",
            str(request.params.get("timeout", 600)),
            "--no-wait",
        ]

    def lookup(self, job: str, operation: Operation) -> Data:
        kind = "image" if operation.endswith("i") else "video"
        data = run([self.exe, "--json", "task", "status", job, "--type", kind])
        return data["data"] if isinstance(data.get("data"), dict) and "status" in data["data"] else data

    def items(self, data: Data, job: str, operation: Operation) -> list[str | Path]:
        kind = "image" if operation.endswith("i") else "video"
        urls = [url for url in _find(data, {kind + "_url", "url", kind + "Url", "output_url"}) if is_url(url)]
        if urls:
            return [*urls]
        assets = _find(data, {f"{kind}_id", "asset_id"}) or _find(data, {"id"})
        if not job or not assets:
            return []

        def download() -> Path:
            folder = self._staging_folder()
            run(
                [self.exe, "--json", "asset", "download", assets[0], "--type", kind, "--dest", str(folder)], timeout=600
            )
            return folder

        folder = _http.retry_read(download)
        return [path for path in sorted(folder.iterdir()) if not path.is_symlink() and path.is_file()]
