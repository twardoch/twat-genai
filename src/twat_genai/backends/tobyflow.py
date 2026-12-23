# this_file: src/twat_genai/backends/tobyflow.py
"""TobyFlow MCP image generation and browser delivery."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import parse_qsl, quote, unquote, urlencode
from uuid import uuid4

from loguru import logger
from slugify import slugify

from twat_genai.backends import _flow, _http, _io
from twat_genai.backends._mcp import CLIBackend, Data, run
from twat_genai.backends._mcp_results import status
from twat_genai.backends._secrets import redact
from twat_genai.backends.base import BackendError, MediaRequest, Operation

EXE = "mcx-tobyflow"
TILE = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
BANANA = re.compile(r"Nano Banana (\d+(?:\.\d+)?)(?: Pro)?", re.I)


def _call(tool: str, *, allow_partial: bool = False, **params: object) -> Data:
    args = [EXE, "--json", tool]
    return run([*args, "--stdin"], stdin=params, allow_partial=allow_partial) if params else run(args)


def _runner(wanted: str | None) -> str:
    online = [r for r in _call("list-runners")["items"] if r["online"]]
    if wanted:
        online = [r for r in online if wanted in (r["runner_id"], r["label"])] or [
            r for r in online if wanted.lower() in r["label"].lower()
        ]
    if len(online) != 1:
        msg = "Choose one online TobyFlow runner with runner or TOBYFLOW_RUNNER"
        raise BackendError(msg)
    return str(online[0]["runner_id"])


def _values(options: list[object]) -> list[object]:
    return [item["value"] if isinstance(item, dict) else item for item in options]


def _pick_model(provider: str, model: str | None, params: Data, refs: int) -> str | None:
    catalogue = _call("list-capabilities")
    config = catalogue["api_configs"][provider]["configs"]
    rows = [row for row in catalogue["provider_models"] if row["media_type"] == "image" and row["provider"] == provider]
    chosen: Data
    if model:
        chosen = next((m for m in rows if slugify(model) in (slugify(m["value"]), slugify(m.get("name", "")))), {})
        if not chosen:
            msg = f"Unknown TobyFlow model {model!r}"
            raise BackendError(msg)
    else:
        ranked = [(float(match[1]), m) for m in rows if (match := BANANA.fullmatch(m["value"]))]
        chosen = (
            max(ranked, key=lambda pair: pair[0])[1] if ranked else next((m for m in rows if m.get("is_default")), {})
        )
    settings = chosen.get("config") or {}
    sizes = _values(settings.get("generation_resolutions", {}).get("options", []))
    if provider == "flow" and "2k" not in sizes:
        msg = "Choose a Flow model supporting 2k generation"
        raise BackendError(msg)
    ratios = settings.get("web_image_ratios") or _values((config.get("ratios") or {}).get("image", []))
    levels = _values(settings.get("thinking_levels", {}).get("options", []))
    for key, allowed in (("ratio", ratios), ("thinking", levels)):
        if key in params and params[key] not in allowed:
            msg = f"Choose {key} from {allowed}"
            raise BackendError(msg)
    limit = (settings.get("max_ref_images") or config.get("max_ref_images") or {}).get("image")
    if limit is not None and refs > limit:
        msg = f"This model takes at most {limit} references"
        raise BackendError(msg)
    return str(chosen["value"]) if chosen else None


def _browser(tool: str, **params: object) -> Data:
    """Delivery commands are themselves async. Never repeat the command."""
    job_id = _call(tool, **params)["job_id"]
    word = "unreadable"

    def check() -> Data | None:
        nonlocal word
        data = _call("get-job", job_id=job_id, allow_partial=True)  # other saved items may have failed
        result = status(data, TobyFlowBackend.completed_states, TobyFlowBackend.failed_states)
        word = result.word
        if result.outcome == "unreadable":
            msg = f"Unreadable TobyFlow {tool} job {job_id}: {_io.compact(data)}"
            raise _http.ReadError(msg)
        if result.outcome == "failed":
            msg = f"TobyFlow {tool} job {job_id} failed: {_io.compact(data)}"
            raise BackendError(msg)
        return result.body if result.outcome == "completed" else None

    result = _http.poll(lambda: _http.retry_read(check), timeout=120)
    if result is None:
        msg = redact(f"TobyFlow {tool} job {job_id}: {word}")
        logger.warning(msg)
        raise _http.ReadError(msg)
    return result


def _download(filename: str) -> Path:
    folder = Path(os.environ.get("TOBYFLOW_DOWNLOADS", Path.home() / "Downloads")).expanduser().resolve()
    suffixes = (".png", ".jpg", ".jpeg", ".webp")
    reported = Path(filename).suffix
    for suffix in ([reported] if reported.lower() in suffixes else []) + list(suffixes):
        path = (folder / filename).with_suffix(suffix).resolve()
        if path.is_relative_to(folder) and path.is_file():
            return path
    msg = "TobyFlow image unavailable. Set TOBYFLOW_DOWNLOADS to Chrome's download folder"
    raise BackendError(msg)


class TobyFlowBackend(CLIBackend):
    name = "tobyflow"
    completed_states = frozenset({"completed"})
    failed_states = frozenset({"failed", "cancelled"})
    exe = EXE
    operations = frozenset({"t2i", "i2i"})

    def models(self) -> list[Data]:
        rows = _call("list-capabilities").get("provider_models")
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and (row.get("media_type") != "image" or (row.get("value") and row.get("provider")))
            for row in rows
        ):
            msg = "Missing TobyFlow provider_models"
            raise BackendError(msg)
        return [
            _io.compact({"id": m["value"], "provider": m["provider"]}) for m in rows if m.get("media_type") == "image"
        ]

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        _flow.profile_args(params.pop("profile", None))
        provider = params.pop("provider", "flow")
        count = params.pop("count", 1)
        if type(count) is not int or not 1 <= count <= (4 if provider == "flow" else 1):
            msg = "count must be 1-4 for Flow or 1 for other providers"
            raise BackendError(msg)
        for key, choices in (
            ("download_resolution", ("2k", "4k", "8k")),
            ("gen_mode", ("web", "api", "auto")),
            ("watermark", ("inherit", "clean", "original")),
            ("engine", ("tf", "oc")),
            ("upscale_engine", ("tf", "oc")),
        ):
            if key in params and params[key] not in choices:
                msg = f"Choose {key} from {choices}"
                raise BackendError(msg)
        size = params.pop("download_resolution", "4k")
        upscale = params.pop("upscale_engine", "oc")
        refs = [i for i in request.images if TILE.fullmatch(i)]
        if refs and len(refs) != len(request.images):
            msg = "Do not mix Flow IDs with files or URLs"
            raise BackendError(msg)
        if params.pop("engine", "tf") == "oc":
            if provider != "flow" or (size != "2k" and upscale != "oc"):
                msg = "OpenCLI requires Flow and uses its own upscaler"
                raise BackendError(msg)
            return _flow.image(request, params, refs, count)
        runner = params.pop("runner", None) or os.getenv("TOBYFLOW_RUNNER")
        if unknown := params.keys() - {
            "ratio",
            "thinking",
            "quality",
            "watermark",
            "character",
            "gen_mode",
            "batch_name",
        }:
            msg = f"Unknown TobyFlow options: {sorted(unknown)}"
            raise BackendError(msg)
        payload: Data = {"provider": provider, "prompt": request.prompt, "idempotency_key": str(uuid4())}
        if provider == "flow":
            payload.update(count=count, resolution="2k", download_resolution="2k", auto_download=False)
        if request.images:
            if refs:
                payload["reuse_refs"] = [{"provider": "flow", "tile_id": i} for i in refs]
            else:
                payload["refs"] = [
                    i if _io.is_url(i) else _io.make_data_uri(*_io.image_file(i)[1:]) for i in request.images
                ]
        model = request.model
        if not request.dry_run:
            model = _pick_model(provider, model, params, len(request.images))
            runner = _runner(runner)
        if model:
            payload["model"] = model
        if runner:
            payload["runner_id"] = runner
        aliases = {"thinking": "flow_thinking_level", "quality": "image_quality", "watermark": "watermark_mode"}
        payload.update({aliases.get(k, k): v for k, v in params.items()})
        return [EXE, "--json", "gen-image", "--stdin", json.dumps(payload)]

    def submit(self, args: list[str], timeout: float = 120) -> Data:
        if args[0] == "opencli":
            return super().submit(args, max(timeout, 1800))
        payload = json.loads(args[-1])
        since = int(time.time() * 1000)
        data = run(args[:-1], stdin=payload, paid=True, timeout=timeout, allow_partial=True)
        return data | {"runner_id": payload["runner_id"], "since": since}

    def ids(self, data: Data, request: MediaRequest) -> list[str]:
        profile = request.params.get("profile")
        if request.params.get("engine") == "oc":
            tiles = list(dict.fromkeys(_flow.tiles(data, request.params.get("download_resolution", "4k"), profile)))
            count = request.params.get("count", 1)
            if tiles and len(tiles) != count:
                tiles[0] += f"&received={len(tiles)}&count={count}"
                if request.params.get("wait", True):
                    return tiles
                token = f"{request.operation}:{','.join(tiles)}"
                msg = f"Received {len(tiles)} of {count} Flow images. Fetch with query: {token}"
                raise BackendError(msg)
            return tiles
        if not data.get("job_id"):
            return []
        metadata = urlencode(
            {
                "runner_id": data["runner_id"],
                "provider": request.params.get("provider", "flow"),
                "upscale": request.params.get("upscale_engine", "oc"),
                "size": request.params.get("download_resolution", "4k"),
                "count": request.params.get("count", 1),
                "since": data["since"],
                **_flow.prompt_hashes(request.prompt),
                **({"profile": profile} if profile else {}),
            }
        )
        return [f"{quote(str(data['job_id']), safe='')}?{metadata}"]

    def lookup(self, job: str, operation: Operation) -> Data:  # noqa: ARG002
        if job.startswith("oc:"):
            return {"status": "completed"}
        data = _call("get-job", job_id=unquote(job.partition("?")[0]), allow_partial=True)
        # A browser delivery failure can leave completed tiles in saved results.
        if (
            "?" in job
            and data.get("status") in self.failed_states
            and (data.get("delivery_failed") or data.get("generated_result_count") or data.get("result_count"))
        ):
            if not data.get("delivery_failed"):
                self._failures.append(f"{job} failed: {_io.compact(data)}")
            return {"status": "completed", "images": data.get("images", []), "delivery_status": "failed"}
        control = data.get("execution_control")
        state = control.get("state") if isinstance(control, dict) else control
        if state in ("paused", "limited", "stopped"):
            msg = f"TobyFlow needs attention in Chrome: {state}"
            raise BackendError(msg)
        return data

    def items(self, data: Data, job: str, operation: Operation) -> list[str | Path]:
        direct = super().items(data, job, operation)
        if "?" not in job:
            return direct
        meta = dict(parse_qsl(job.partition("?")[2]))
        key = unquote(job.partition("?")[0])
        count = int(meta.get("count", "1"))
        if job.startswith("oc:"):
            if "received" in meta:
                self._failures.append(f"Received {meta['received']} of {count} Flow images")
            return [_flow.download(key[3:], meta["size"], meta["project"], self._staging_folder(), meta.get("profile"))]
        ids = _flow.item_ids(data)
        if direct and not ids and not data.get("delivery_status"):
            if len(direct) < count:
                self._failures.append(f"Only {len(direct)} of {count} images returned")
            return direct
        context = {"provider": meta["provider"], "runner_id": meta["runner_id"]}
        saved = _browser("list-saved-results", **context, media_type="image", limit=100)
        rows = _flow.saved_rows(saved["results"], key, ids, meta)
        if len(rows) != count:
            msg = f"Found {len(rows)} of {count} images in TobyFlow saved results"
            if not rows or len(rows) > count:
                raise BackendError(msg)
            self._failures.append(msg)
        files: list[str | Path] = []
        for row in rows:
            try:
                files.append(self._deliver(row, saved.get("project_id"), meta, context))
            except (BackendError, OSError, TypeError, KeyError, ValueError, IndexError) as exc:
                if len(rows) == 1:
                    raise
                self._failures.append(f"{row.get('identity')}: {exc}")
        return files

    def _deliver(self, row: Data, project: str | None, meta: dict[str, str], context: Data) -> Path:
        if meta["provider"] == "flow" and meta.get("upscale") == "oc" and meta["size"] != "2k":
            return _flow.download(row["identity"], meta["size"], project, self._staging_folder(), meta.get("profile"))
        selector = {k: row[k] for k in ("source", "id", "prompt_index", "result_index", "identity") if k in row}
        size = {"download_resolution": meta["size"]} if meta["provider"] == "flow" else {}
        item = _browser("get-saved-media", **context, **size, results=[selector], delivery="browser")["downloads"][0]
        if size and item.get("actual_resolution") != meta["size"]:
            msg = f"TobyFlow did not deliver {meta['size']}"
            raise BackendError(msg)
        return _download(item["filename"])
