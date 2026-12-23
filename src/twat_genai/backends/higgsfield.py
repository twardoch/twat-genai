# this_file: src/twat_genai/backends/higgsfield.py
"""Higgsfield's model catalogue and media IDs."""

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import CLIBackend, Data, command, run
from twat_genai.backends.base import BackendError, MediaRequest


class HiggsfieldBackend(CLIBackend):
    name = "higgsfield"
    completed_states = frozenset({"done", "completed", "succeeded"})
    submit_timeout = 300
    exe = "mcx-higgsfield"
    status_tool = "higgsfield--job-status"
    status_field = "job_id"

    def models(self) -> list[Data]:
        rows: dict[str, Data] = {}
        seen = set()
        cursor = None
        while True:
            data = run(
                command(self.exe, "higgsfield--models-explore", {"action": "list", "limit": 100, "after": cursor}),
                kind="listing",
            )
            if not isinstance(data.get("items"), list):
                msg = "Higgsfield catalogue has no items list"
                raise BackendError(msg)
            for item in data["items"]:
                if not isinstance(item, dict) or not all(
                    isinstance(item.get(k), str) and item[k].strip() for k in ("id", "output_type")
                ):
                    msg = "Expected Higgsfield model id and output_type"
                    raise BackendError(msg)
                rows[item["id"]] = {"id": item["id"], "kind": item["output_type"]}
            cursor = data.get("next_page_token")
            if not cursor and not data.get("has_more"):
                return [_io.compact(rows[key]) for key in sorted(rows)]
            if not cursor or not isinstance(cursor, str) or cursor in seen:
                msg = "Missing or repeated Higgsfield catalogue cursor"
                raise BackendError(msg)
            seen.add(cursor)

    def _reference(self, image: str, dry: bool) -> str:
        if _io.is_url(image):
            if dry:
                return image
            args = command(self.exe, "higgsfield--media-import-url", {"type": "image", "url": image})
            return str(run(args, kind="preparation")["media_id"])
        name, data, mime = _io.image_file(image)
        if dry:
            return image
        args = command(self.exe, "higgsfield--media-upload", {"filename": name, "content_type": mime})
        info = run(args, kind="preparation")["uploads"][0]
        _http.submit("PUT", info["upload_url"], headers={"Content-Type": mime}, content=data)
        confirm = command(self.exe, "higgsfield--media-confirm", {"type": "image", "media_id": info["media_id"]})
        run(confirm, kind="preparation")
        return str(info["media_id"])

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        video = request.operation.endswith("v")
        if video:
            _io.check_image_count(request, 1)
        if "ratio" in params:
            params["aspect_ratio"] = params.pop("ratio")
        model = request.model or ("seedance_2_0" if video else "nano_banana_2_1")
        payload = {"prompt": request.prompt, "model": model, **params}
        kind = "video" if video else "image"
        tool = "higgsfield--generate-" + kind
        if request.images:
            command(self.exe, tool, {"params": payload})
            if not request.dry_run:
                for image in request.images[1:]:
                    self._reference(image, dry=True)
            role = "start_image" if video else "image_references"
            payload["medias"] = [
                {"value": self._reference(image, request.dry_run), "role": role} for image in request.images
            ]
        return command(self.exe, tool, {"params": payload})
