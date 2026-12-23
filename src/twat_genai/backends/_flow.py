# this_file: src/twat_genai/backends/_flow.py
"""TobyFlow saved results and alternative Flow commands."""

import hashlib
from pathlib import Path
from urllib.parse import quote, urlencode

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp import Data, run
from twat_genai.backends._mcp_results import refused
from twat_genai.backends.base import BackendError, MediaRequest


def profile_args(profile: str | None) -> list[str]:
    if profile is None:
        return []
    if not isinstance(profile, str) or not profile.strip() or profile.startswith("-"):
        msg = "Invalid Flow profile"
        raise BackendError(msg)
    return ["--profile", profile]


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
        *profile_args(request.params.get("profile")),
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


def tiles(data: Data, size: str, profile: str | None) -> list[str]:
    result = []
    rows = [row for row in data.get("items", []) if isinstance(row, dict) and row.get("id")]
    # A failed tile has nothing to download. Its status row still reports the failure.
    rows = [row for row in rows if not refused(row)]
    project = next((row["project"] for row in rows if row.get("project")), "")
    for row in rows:
        meta = urlencode(
            {"project": row.get("project") or project, "size": size, **({"profile": profile} if profile else {})}
        )
        result.append(f"oc:{quote(str(row['id']), safe='')}?{meta}")
    return result


def download(tile: str, size: str, project: str | None, folder: Path, profile: str | None) -> Path:
    if not tile or tile.startswith("-") or size not in ("2k", "4k", "8k") or (project and project.startswith("-")):
        msg = "Invalid Flow tile, project or resolution"
        raise BackendError(msg)
    args = ["opencli", *profile_args(profile), "vexy-flow", "download", "-f", "json", tile, "--size", size]
    if project:
        args.extend(["--project", project])
    rows = _http.retry_read(lambda: run([*args, "--out", str(folder)], kind="result", timeout=1800))["items"]
    path = (folder / Path(rows[0]["path"])).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        msg = "OpenCLI did not save the requested tile in its output folder"
        raise BackendError(msg)
    return path


def prompt_hashes(prompt: str) -> dict[str, str]:
    """The provider shortens long prompts to 200 characters plus an ellipsis."""
    hashes = {"prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()}
    if len(prompt) > 200:
        hashes["short_hash"] = hashlib.sha256((prompt[:200] + "…").encode()).hexdigest()
    return hashes


def item_ids(data: Data) -> set[str]:
    return {
        str(item[k])
        for item in data.get("images", [])
        if isinstance(item, dict)
        for k in ("tile_id", "item_id", "id")
        if item.get(k)
    }


def saved_rows(results: list[Data], job_id: str, ids: set[str], meta: dict[str, str]) -> list[Data]:
    candidates = [r for r in results if not r.get("job_id") or str(r["job_id"]) == job_id]
    rows = [
        r
        for r in candidates
        if r.get("job_id") or any(str(r.get(key, "")) in ids for key in ("identity", "tile_id", "item_id", "id"))
    ]
    if not rows and "since" in meta:
        hashes = {meta.get("prompt_hash"), meta.get("short_hash")}
        rows = [
            r
            for r in candidates
            if r.get("created_at", 0) >= int(meta["since"])
            and r.get("prompt")
            and hashlib.sha256(r["prompt"].encode()).hexdigest() in hashes
        ]
    for row in rows:
        if row.get("tile_id") and not row.get("identity"):
            row["identity"] = row["tile_id"]
    return sorted(rows, key=lambda r: (r.get("prompt_index", 0), r.get("result_index", 0)))
