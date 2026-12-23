# this_file: src/twat_genai/backends/_flow.py
"""TobyFlow's alternative Flow commands. Generation returns existing tile IDs."""

from pathlib import Path
from urllib.parse import quote, urlencode

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import Data, run
from twat_genai.backends.base import BackendError, MediaRequest


def image(request: MediaRequest, params: Data, refs: list[str], count: int) -> list[str]:
    yes = params.pop("yes", False)
    if not isinstance(yes, bool):
        msg = "yes must be a boolean to approve Flow credit use"
        raise BackendError(msg)
    if unknown := params.keys() - {"ratio", "thinking", "project"}:
        msg = f"Unsupported Flow options: {sorted(unknown)}"
        raise BackendError(msg)
    args = [
        "opencli",
        "vexy-flow",
        "image",
        "-f",
        "json",
        "--size",
        "none",
        "--wait",
        str(int(float(request.params.get("timeout", 600)))),
    ]
    if request.images:
        if not refs:
            for image in request.images:
                if _io.is_url(image):
                    msg = "OpenCLI accepts local files or Flow tile IDs"
                    raise BackendError(msg)
                _io.image_file(image)
                refs.append(str(Path(image).expanduser().resolve()))
        if len(refs) > 1 and any("," in ref for ref in refs):
            msg = "Multiple OpenCLI input paths cannot contain commas"
            raise BackendError(msg)
        args.extend(["--image", ",".join(refs)])
    options = {
        "model": request.model,
        "ratio": params.get("ratio"),
        "resolution": "2k",
        "thinking": params.get("thinking"),
        "count": count,
        "project": params.get("project"),
    }
    for key, value in options.items():
        if value is not None:
            if str(value).startswith("-"):
                msg = f"Invalid Flow {key} value"
                raise BackendError(msg)
            args.extend(["--" + key, str(value)])
    if yes:
        args.append("--yes")
    return [*args, "--", request.prompt]


def tiles(data: Data, size: str) -> list[str]:
    result = []
    for row in data.get("items", []):
        if not isinstance(row, dict) or not row.get("id") or not row.get("project"):
            msg = f"Invalid Flow response. Check existing tiles before submitting again: {_io.compact(data)}"
            raise BackendError(msg)
        meta = urlencode({"project": row["project"], "size": size})
        result.append(f"oc:{quote(str(row['id']), safe='')}?{meta}")
    return result


def download(tile: str, size: str, project: str | None, folder: Path) -> Path:
    if not tile or tile.startswith("-") or size not in ("2k", "4k", "8k") or (project and project.startswith("-")):
        msg = "Invalid Flow tile, project or resolution"
        raise BackendError(msg)
    args = ["opencli", "vexy-flow", "download", "-f", "json", tile, "--size", size]
    if project:
        args.extend(["--project", project])
    rows = _http.retry_read(lambda: run([*args, "--out", str(folder)], timeout=1800))["items"]
    path = (folder / Path(rows[0]["path"])).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        msg = "OpenCLI did not save the requested tile in its output folder"
        raise BackendError(msg)
    return path
