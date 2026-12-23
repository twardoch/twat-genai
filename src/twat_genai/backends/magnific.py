# this_file: src/twat_genai/backends/magnific.py
"""Magnific image references and video keyframes."""

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import CLIBackend, Data, command, run
from twat_genai.backends.base import BackendError, MediaRequest, Operation


class MagnificBackend(CLIBackend):
    name = "magnific"
    completed_states = frozenset({"completed"})
    status_rows = "results"
    batch_status = True
    exe = "mcx-magnific"

    def models(self) -> list[Data]:
        result = []
        for kind in ("images", "video"):
            data = run(command(self.exe, f"magnific--{kind}-models-list", {}), kind="listing")
            for row in data.get("models") or data.get("items") or data.get("modes", []):
                model = (row.get("slug") or row.get("id") or row["mode"]) if isinstance(row, dict) else row
                result.append({"id": model, "kind": kind})
        return [_io.compact(row) for row in result]

    def _reference(self, image: str, dry: bool) -> str:
        if _io.is_url(image):
            if dry:
                return image
            result = run(command(self.exe, "magnific--creations-upload-image", {"url": image}), kind="preparation")
        else:
            name, data, mime = _io.image_file(image)
            if dry:
                return image
            args = command(self.exe, "magnific--creations-request-upload", {"count": 1, "mime_type": mime})
            info = run(args, kind="preparation")["uploads"][0]
            _http.submit(
                "PUT",
                info.get("directUploadUrl") or info["proxyUploadUrl"],
                headers={"Content-Type": mime},
                content=data,
            )
            result = run(
                command(self.exe, "magnific--creations-finalize-upload", {"path": info["path"], "file_name": name}),
                kind="preparation",
            )
        for item in [
            result,
            result.get("creation", {}),
            *result.get("creations", []),
            *result.get("results", []),
            *result.get("uploads", []),
        ]:
            identifier = item.get("identifier")
            if isinstance(identifier, str) and identifier:
                return identifier
        msg = "Magnific returned no image identifier"
        raise BackendError(msg)

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        _io.check_image_count(request, 1)
        video = request.operation.endswith("v")
        if video:
            tool = "magnific--video-generate"
            values = {"duration": params.pop("duration", 5), "slug": request.model}
        else:
            tool = "magnific--images-generate"
            values = {"count": params.pop("n", 1), "mode": request.model}
        values = {"prompt": request.prompt, **values, "aspect_ratio": params.pop("ratio", None), **params}
        if request.images:
            command(self.exe, tool, values)
            ref = self._reference(request.images[0], request.dry_run)
            if video:
                values["keyframes"] = {"start": {"type": "image", "url": ref}}
            else:
                values["references"] = [{"type": "image", "identifier": ref}]
        return command(self.exe, tool, values)

    def lookup(self, job: str, operation: Operation) -> Data:  # noqa: ARG002
        ids = job.split(",")
        return run(
            command(self.exe, "magnific--creations-wait", {"identifiers": ids, "timeout_seconds": 1}),
            kind="result",
        )
