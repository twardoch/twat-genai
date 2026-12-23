# this_file: src/twat_genai/backends/heygen.py
"""HeyGen Video Agent and image animation."""

import hashlib
from typing import ClassVar

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import CLIBackend, Data, command, run
from twat_genai.backends.base import BackendError, MediaRequest, Operation


class HeyGenBackend(CLIBackend):
    name = "heygen"
    completed_states = frozenset({"done", "completed", "success"})
    failed_states = frozenset({"cancelled", "failed", "error", "canceled"})
    exe = "mcx-heygen"
    operations: ClassVar[frozenset[Operation]] = frozenset({"t2v", "i2v"})

    def models(self) -> list[Data]:
        data = run([self.exe, "heygen--list-video-agent-styles"])
        rows = data.get("styles") or data.get("items") or data.get("data", [])
        if isinstance(rows, dict):
            rows = rows.get("styles", [])
        styles = [(r.get("id") or r.get("style_id")) if isinstance(r, dict) else r for r in rows]
        return [{"id": _io.compact(style)} for style in styles if style]

    def _asset(self, image: str) -> str:
        name, data, mime = _io.image_file(image)
        args = {
            "filename": name,
            "content_type": mime,
            "size_bytes": len(data),
            "checksum_sha256": hashlib.sha256(data).hexdigest(),
        }
        info = run([self.exe, *command(self.exe, "heygen--create-asset-upload", args)[2:]])
        asset = info.get("asset_id") or info["id"]
        if not isinstance(asset, str) or not asset:
            msg = "HeyGen returned no asset ID"
            raise BackendError(msg)
        _http.submit(
            "PUT",
            info.get("upload_url") or info["url"],
            headers=info.get("upload_headers") or {"Content-Type": mime},
            content=data,
        )
        run([self.exe, "heygen--complete-asset-upload", "--asset-id", asset])
        return asset

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        if request.operation == "t2v":
            tool = "heygen--create-video-agent"
            params = {"mode": "generate", "prompt": request.prompt, "style_id": request.model, **params}
        else:
            _io.check_image_count(request, 1)
            if request.model:
                msg = "HeyGen styles apply only to t2v"
                raise BackendError(msg)
            tool = "heygen--create-video-from-image"
            image = request.images[0]
            if _io.is_local_media(image, allow_id=True):
                command(self.exe, tool, params)
                if request.dry_run:
                    _io.image_file(image)
                else:
                    image = self._asset(image)
            params = {"image": image, "motion_prompt": request.prompt, **params}
        return [self.exe, *command(self.exe, tool, params)[2:]]

    def lookup(self, job: str, operation: Operation) -> Data:  # noqa: ARG002
        return run([self.exe, "heygen--get-video", "--video-id", job], allow_partial=True)
