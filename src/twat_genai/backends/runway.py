# this_file: src/twat_genai/backends/runway.py
"""Runway plan via the current Runway MCP connection."""

import json
import re

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import CLIBackend, Data, checked, command, reference, run, schema
from twat_genai.backends.base import BackendError, MediaRequest


class RunwayBackend(CLIBackend):
    name = "runway"
    completed_states = frozenset({"completed", "succeeded"})
    failed_states = frozenset({"cancelled", "failed", "error", "canceled"})
    exe = "mcx-runway2"
    status_tool = "get-task"
    status_field = "id"

    def models(self) -> list[Data]:
        data = run(command(self.exe, "whoami", {}))
        result = []
        for key, group in data.items():
            if not key.startswith("available") or "model" not in key.lower():
                continue
            groups = group.values() if isinstance(group, dict) else [group]
            for rows in groups:
                for row in rows if isinstance(rows, list) else [rows]:
                    model = row.get("id") or row.get("name") if isinstance(row, dict) else row
                    if isinstance(model, str):
                        result.append({"id": model, "group": key})
        return [_io.compact(row) for row in result]

    def _upload(self, source: str) -> str:
        filename, content, mime = _io.image_file(source)
        params = {"filename": filename, "file_size": len(content), "mime_type": mime}
        info = json.dumps(run(command(self.exe, "init-upload", params)))
        upload = re.search(r"uploadId:\s*([0-9a-f-]{36})", info)
        url = re.search(r'-X PUT [\\]*"([^"\\]+)', info)
        if not upload or not url:
            msg = "Unrecognised Runway upload instructions"
            raise BackendError(msg)
        response = _http.submit("PUT", url[1], headers={"Content-Type": mime}, content=content)
        parts = [{"partNumber": 1, "etag": response.headers["etag"].strip('"')}]
        done = run(command(self.exe, "complete-upload", {"upload_id": upload[1], "parts": parts}))
        if done.get("assetUrl"):
            return str(done["assetUrl"])
        urls = re.findall(r'https://[^\s"<>\\]+', json.dumps(done))
        if len(urls) != 1:
            msg = "Runway returned no unique asset URL"
            raise BackendError(msg)
        return str(urls[0])

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        image = request.operation.endswith("i")
        tool = "generate-image" if image else "generate-video"
        values = {"prompt_text": request.prompt, **params}
        if request.model:
            values["model"] = request.model
        declaration = {} if request.dry_run else schema(self.exe, tool)

        def arguments(ref: str | None) -> list[str]:
            if ref is not None:
                values["reference_images" if image else "start_frame"] = (
                    [{"url": ref, "tag": "ref1"}] if image else {"url": ref}
                )
            if request.dry_run:
                return command(self.exe, tool, values)
            return checked(self.exe, declaration, values)

        return reference(request, self._upload, arguments)
