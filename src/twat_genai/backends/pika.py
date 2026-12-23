# this_file: src/twat_genai/backends/pika.py
"""Pika plan and developer API tools have separate catalogues and billing."""

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import CLIBackend, Data, checked, command, reference, run, schema, tools
from twat_genai.backends._mcp_results import selected
from twat_genai.backends.base import BackendError, MediaRequest

_OPERATIONS = {"t2i": "text-to-image", "i2i": "image-to-image", "t2v": "text-to-video", "i2v": "image-to-video"}
_REFERENCES = ("image-urls", "image-url", "first-frame-image", "first-frame-url", "image", "images")


class PikaBackend(CLIBackend):
    name = "pika"
    completed_states = frozenset({"completed", "success", "succeeded"})
    exe = "mcx-pika2"
    status_tool = "get-job"
    status_field = "job_id"
    upload_tool = "prepare-upload"
    upload_result = "media_url"

    def models(self) -> list[Data]:
        return [
            {"id": model, "tool": t["name"]}
            for t in tools(self.exe)
            if t["name"] in ("create-image", "create-video", "create-audio")
            for p in t.get("parameters", [])
            if p.get("name") == "model"
            for model in p.get("choices", [])
        ]

    def _upload(self, source: str) -> str:
        filename, content, mime = _io.image_file(source)
        params = {} if self.upload_tool == "media-upload" else {"filename": filename}
        args = command(self.exe, self.upload_tool, {**params, "content_type": mime, "size_bytes": len(content)})
        info = run(args, kind="preparation")
        if (
            info.get("method", "PUT" if self.upload_tool == "media-upload" else None) != "PUT"
            or len(content) > info["max_bytes"]
        ):
            msg = "Unsupported Pika upload method or file exceeds the server limit"
            raise BackendError(msg)
        _http.submit("PUT", info["upload_url"], headers=info["headers"], content=content)
        return str(info[self.upload_result])

    def _declaration(self, request: MediaRequest, values: Data) -> tuple[Data, str]:
        image = request.operation.endswith("i")
        name = "create-image" if image else "create-video"
        if request.model:
            values["model"] = request.model
        return ({"name": name} if request.dry_run else schema(self.exe, name)), "image-urls" if image else "image-url"

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        values = {"prompt": request.prompt, **params}
        declaration, field = self._declaration(request, values)

        def arguments(ref: str | None) -> list[str]:
            if ref is not None:
                values[field] = [ref] if field in ("image-urls", "images") else ref
            if request.dry_run:
                return command(self.exe, declaration["name"], values)
            return checked(self.exe, declaration, values)

        return reference(request, self._upload, arguments)


class PikaAPIBackend(PikaBackend):
    name = "pika-api"
    route = "api"
    exe = "mcx-pika-api"
    status_tool = "media-job-status"
    upload_tool = "media-upload"
    upload_result = "url"

    def models(self) -> list[Data]:
        return [
            {"id": t["path"].removeprefix("/v1/media/"), "tool": t["name"]}
            for t in tools(self.exe)
            if t["name"].startswith("media-submit-") and t.get("path", "").startswith("/v1/media/")
        ]

    def _declaration(self, request: MediaRequest, values: Data) -> tuple[Data, str]:  # noqa: ARG002
        image = request.operation.endswith("i")
        model = request.model or ("google/gemini-3.1-flash-image" if image else "bytedance/seedance-2.5")
        suffix = "/" + _OPERATIONS[request.operation]
        path = "/v1/media/" + model.removesuffix(suffix) + suffix
        if request.dry_run:
            return {"name": path}, "image-urls" if image else "image-url"
        matches = [t for t in tools(self.exe) if t.get("path") == path and t["name"].startswith("media-submit-")]
        if len(matches) != 1:
            msg = f"Unknown or ambiguous Pika model/operation {path}"
            raise BackendError(msg)
        declaration = selected(matches[0])
        fields = {p["name"] for p in declaration["parameters"]}
        field = next((key for key in _REFERENCES if key in fields), "")
        if request.images and not field:
            msg = "This model needs structured references. Use service pika-api schema and run"
            raise BackendError(msg)
        return declaration, field
