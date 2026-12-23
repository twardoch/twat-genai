# this_file: src/twat_genai/backends/kling.py
"""Kling account commands, validated against who_am_i."""

from pathlib import Path

from twat_genai.backends._mcp import CLIBackend, Data, run
from twat_genai.backends._mcp_results import selected
from twat_genai.backends._secrets import compact, is_url
from twat_genai.backends.base import BackendError, MediaRequest, Operation

COMMANDS = {"t2i": "text_to_image", "i2i": "image_to_image", "t2v": "text_to_video", "i2v": "image_to_video"}


def _reference(image: str) -> str:
    if is_url(image):
        return image
    path = Path(image).expanduser()
    if not path.is_file():
        msg = f"Input image not found: {image}"
        raise BackendError(msg)
    return str(path.resolve())


def _catalogue() -> Data:
    catalogue = run(["kling", "who_am_i", "--quiet"], kind="listing").get("availableModels")
    if not isinstance(catalogue, dict):
        msg = "Kling returned no availableModels"
        raise BackendError(msg)
    return catalogue


def _models(group: Data | list[Data]) -> list[Data]:
    return group.get("models", []) if isinstance(group, dict) else group


class KlingBackend(CLIBackend):
    name = exe = "kling"
    completed_states = frozenset({"succeed", "succeeded", "completed", "partial_completed"})

    def models(self) -> list[Data]:
        rows = [
            {**entry, "id": entry["model"], "command": tool}
            for tool, group in _catalogue().items()
            for entry in _models(group)
            if isinstance(entry, dict) and entry.get("model")
        ]
        return sorted(compact(rows), key=lambda row: (row["id"], row["command"]))

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        tool = COMMANDS[request.operation]
        refs = [_reference(image) for image in request.images]
        tail = params.pop("tail_image", None)
        if tail is not None and request.operation != "i2v":
            msg = "tail_image requires i2v"
            raise BackendError(msg)
        if not isinstance(params.pop("no_watermark", False), bool):
            msg = "no_watermark must be a boolean"
            raise BackendError(msg)
        count = params.pop("count", None)
        if count is not None and (type(count) is not int or count < 1):
            msg = "count must be a positive integer"
            raise BackendError(msg)
        model = request.model
        fields: Data = {}
        if not request.dry_run:
            group = selected(_catalogue()).get(tool, [])
            if isinstance(group, dict):
                selected(group)
            choices = {m["model"]: m for m in _models(group) if m.get("model")}
            if model is None:
                model = group.get("defaultModel") if isinstance(group, dict) else None
                if model is None and request.operation == "i2i":
                    model = "kling-image-v3_0_omni"
            if model not in choices:
                msg = f"Choose model from {tool}: {', '.join(choices)}"
                raise BackendError(msg)
            fields = {a["name"]: a for a in selected(choices[model]).get("arguments", [])}
        aliases = {
            "aspect_ratio": params.pop("ratio", None),
            "img_resolution" if tool.endswith("image") else "resolution": params.pop("resolution", None),
            "image_count" if "image_count" in fields else "imageCount": count,
            "duration": params.pop("duration", None),
        }
        for key, value in aliases.items():
            if value is not None:
                if key in params:
                    msg = f"Duplicate Kling option {key}"
                    raise BackendError(msg)
                params[key] = value
        args = [self.exe, tool, "--model", model or "<default>", "--prompt", request.prompt]
        for key, value in params.items():
            if value is None:
                continue
            if not request.dry_run:
                if key not in fields:
                    msg = f"{model} does not declare argument {key}"
                    raise BackendError(msg)
                selected(fields[key])
            args.extend(["--" + key, str(value).lower() if isinstance(value, bool) else str(value)])
        for ref in refs:
            args.extend(["--image", ref])
        if tail is not None:
            args.extend(["--tailImage", _reference(tail)])
        return [*args, "--quiet"]

    def ids(self, data: Data, request: MediaRequest) -> list[str]:
        prefix = "clean:" if request.params.get("no_watermark") else ""
        return [prefix + job for job in super().ids(data, request)]

    def plain_id(self, job: str) -> str:
        return job.removeprefix("clean:")

    def lookup(self, job: str, operation: Operation) -> Data:  # noqa: ARG002
        value = self.plain_id(job)
        if not value or value.startswith("-"):
            msg = "Invalid Kling generation ID"
            raise BackendError(msg)
        return run([self.exe, "query_tasks", value, "--quiet"], kind="result")

    def items(self, data: Data, job: str, operation: Operation) -> list[str | Path]:  # noqa: ARG002
        if str(data.get("status", "")).lower() == "partial_completed":
            self._failures.append("Kling only partially completed this generation")
        works = data.get("works", [data])
        if job.startswith("clean:"):
            urls = [work.get("urlWithoutWatermark") or work.get("url_without_watermark") for work in works]
        else:
            urls = [work.get("url") for work in works]
        if not all(isinstance(url, str) and is_url(url) for url in urls):
            msg = "Kling work missing requested URL"
            raise BackendError(msg)
        return urls
