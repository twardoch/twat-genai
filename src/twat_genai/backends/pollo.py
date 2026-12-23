# this_file: src/twat_genai/backends/pollo.py
"""Pollo web plan via MCP, with a credit check before each generation."""

import math

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import CLIBackend, Data, checked, command, reference, run, schema
from twat_genai.backends.base import BackendError, MediaRequest


class PolloBackend(CLIBackend):
    name = "pollo"
    completed_states = frozenset({"succeed", "completed", "succeeded"})
    failed_states = frozenset({"cancelled", "fail", "failed", "error", "canceled"})
    status_rows = "generations"
    exe = "mcx-pollo"
    status_tool = "pollo--get-generation-status"
    status_field = "task_id"

    def models(self) -> list[Data]:
        data = run(command(self.exe, "pollo--list-models", {}))
        rows = data.get("models") or data.get("items") or data.get("data") or []
        models = []
        for row in rows:
            model = row.get("id") or row.get("model") or row.get("alias") if isinstance(row, dict) else row
            if isinstance(model, str) and model:
                models.append({"id": model})
        return [_io.compact(row) for row in models]

    def _upload(self, source: str) -> str:
        filename, content, mime = _io.image_file(source)
        params = {"browser_upload": True, "filename": filename, "content_type": mime, "type": "image"}
        signed = run(command(self.exe, "pollo--upload-image", params))
        _http.submit("PUT", signed["sign"], headers={"Content-Type": mime}, content=content)
        return str(run(command(self.exe, "pollo--upload-image", {"upload_key": signed["uploadKey"]}))["accessURL"])

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        image = request.operation.endswith("i")
        kind = "image" if image else "video"
        tool = "pollo--generate-" + kind
        brand = params.pop("brand", None)
        if bool(request.model) != bool(brand):
            msg = "Specify both brand and model"
            raise BackendError(msg)
        inputs = {**params, "prompt": request.prompt}
        values = {
            "brand": brand or ("openai" if image else "bytedance"),
            "model": request.model or ("gpt-image-2-5" if image else "seedance-2-5"),
            "input": inputs,
        }
        declaration = {} if request.dry_run else schema(self.exe, tool, exact=True)

        def arguments(ref: str | None) -> list[str]:
            if ref is not None:
                inputs["images" if image else "image"] = [ref] if image else ref
            if request.dry_run:
                return command(self.exe, tool, values)
            return checked(self.exe, declaration, values)

        args = reference(request, self._upload, arguments)
        if request.dry_run:
            return args
        account = run(command(self.exe, "pollo--account-status", {}))
        quote = run(command(self.exe, "pollo--estimate-generation-cost", {**values, "type": kind}))
        available = float(account["credit"]["availableCredits"])
        cost = float(quote["discountCost"])
        if not (0 <= cost <= available < math.inf):
            msg = "Pollo credit check failed. No generation submitted"
            raise BackendError(msg)
        return args
