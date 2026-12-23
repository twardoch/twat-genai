# this_file: src/twat_genai/backends/_mcp.py
"""One-shot account CLI calls and the mcp2cli wire format."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from abc import abstractmethod
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp_results import Data as Data  # noqa: PLC0414 - exported for adapters
from twat_genai.backends._mcp_results import completed, decode, job_ids, media
from twat_genai.backends._secrets import compact, redact
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult, Operation, Route


def _text(value: bytes | str | None) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else value or ""


def run(args: list[str], *, timeout: float = 120, paid: bool = False, stdin: Data | None = None) -> Data:
    """Never replay a command, even when shutdown hangs after a complete answer."""
    exe = args[0]
    hint = {
        "opencli": "sign in to Flow with the vexy-flow commands available",
        "kling": "run kling login",
        "pixverse": "run pixverse auth login",
        "pollo": "run pollo auth login",
    }.get(exe, "sign in to its MCP connection")
    missing = f"Install {exe} and {hint}"
    if not shutil.which(exe):
        raise BackendError(missing)
    env = None
    if exe == "mcx-tobyflow":
        auth = _io.api_key("TOBYFLOW_MCP_AUTH", "TOBYFLOW_MCP_KEY")
        env = {**os.environ, "TOBYFLOW_MCP_AUTH": os.environ.get("TOBYFLOW_MCP_AUTH") or f"Bearer {auth}"}
    problem = ""
    try:
        result = subprocess.run(  # noqa: S603
            args,
            capture_output=True,
            check=False,
            timeout=timeout,
            env=env,
            input=json.dumps(stdin).encode() if stdin is not None else None,
            stdin=subprocess.DEVNULL if stdin is None else None,
        )
        out, err = _text(result.stdout), _text(result.stderr)
        if result.returncode:
            problem = f"exited {result.returncode}"
    except FileNotFoundError:
        raise BackendError(missing) from None
    except subprocess.TimeoutExpired as exc:
        out, err = _text(exc.stdout), _text(exc.stderr)
        problem = "timed out"
    except (OSError, ValueError) as exc:
        msg = f"{exe}: {exc}"
        raise BackendError(msg) from None
    if not problem and args[:4] == ["pixverse", "--json", "asset", "download"] and not out.strip():
        return {}
    if not problem or problem == "timed out":
        try:
            data = decode(out, exe)
            if not problem or data:
                return data
        except (ValueError, TypeError, KeyError, AttributeError):
            problem = problem or "returned an error or invalid JSON"
    detail = redact(f"{out}\n{err}".strip())
    message = f"{exe} {problem}: {detail}"
    if paid:
        message += f"\n{_http.MAYBE_ACCEPTED}"
    raise _http.ReadError(message)


def reference(request: MediaRequest, upload: Callable[[str], str]) -> str | None:
    _io.check_image_count(request, 1)
    if not request.images:
        return None
    image = request.images[0]
    if image.startswith("https://"):
        return image
    if _io.is_url(image):
        msg = "Use an HTTPS image reference"
        raise BackendError(msg)
    if request.dry_run:
        _io.image_file(image)
        return image
    return upload(image)


def command(exe: str, tool: str, params: Data) -> list[str]:
    """Encode MCP arguments individually, preserving nested JSON and booleans."""
    args = [exe, "--json", tool]
    for key, value in params.items():
        if value is not None:
            args.extend(
                [
                    "--" + key.replace("_", "-"),
                    json.dumps(value) if isinstance(value, (list, dict, bool)) else str(value),
                ]
            )
    return args


def tools(exe: str) -> list[Data]:
    rows = run([exe, "--list", "--json"]).get("items")
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in rows)
    ):
        msg = f"No tools from {exe}. Check its MCP connection and sign in"
        raise BackendError(msg)
    return [compact(row, shorten=False) for row in rows]


def schema(exe: str, name: str, *, exact: bool = False) -> Data:
    matches = [t for t in tools(exe) if t["name"] == name or (not exact and t["name"].split("--")[-1] == name)]
    if len(matches) != 1 or not name or name.startswith("-"):
        msg = f"Unknown or ambiguous tool {name!r}. Run tools first"
        raise BackendError(msg)
    return matches[0]


def checked(exe: str, declaration: Data, params: Data) -> list[str]:
    values = {k.replace("_", "-"): v for k, v in params.items() if v is not None}
    parameters = declaration.get("parameters")
    if not isinstance(parameters, list) or not all(
        isinstance(p, dict) and isinstance(p.get("name"), str) for p in parameters
    ):
        msg = "Invalid MCP parameter schema"
        raise BackendError(msg)
    fields = {p["name"]: p for p in parameters}
    if len(fields) != len(parameters) or len(values) != sum(v is not None for v in params.values()):
        msg = "Duplicate MCP parameter"
        raise BackendError(msg)
    if unknown := values.keys() - fields.keys():
        msg = f"Unknown parameters: {sorted(unknown)}"
        raise BackendError(msg)
    for key, field in fields.items():
        if field.get("required") and key not in values:
            msg = f"Missing required parameter: {key}"
            raise BackendError(msg)
        if key in values and field.get("choices") and values[key] not in field["choices"]:
            msg = f"{key} must be one of {field['choices']}"
            raise BackendError(msg)
    return command(exe, declaration["name"], values)


class CLIBackend(Backend):
    """Provider adapters map requests to argv and identify their read-only status command."""

    route: ClassVar[Route] = "plan"
    operations: ClassVar[frozenset[Operation]] = frozenset({"t2i", "i2i", "t2v", "i2v"})
    exe: ClassVar[str]
    status_tool: ClassVar[str]
    status_field: ClassVar[str]
    batch_status: ClassVar[bool] = False

    @abstractmethod
    def build(self, request: MediaRequest, params: Data) -> list[str]:
        """Do any free preparation, returning the sole generation command."""

    def submit(self, args: list[str]) -> Data:
        return run(args, paid=True)

    def lookup(self, job: str, operation: Operation) -> Data:  # noqa: ARG002
        return run(command(self.exe, self.status_tool, {self.status_field: job}))

    def ids(self, data: Data, request: MediaRequest) -> list[str]:  # noqa: ARG002
        return job_ids(data)

    def items(self, data: Data, job: str, operation: Operation) -> list[str | Path]:  # noqa: ARG002
        return [*media(data)]

    def generate(self, request: MediaRequest) -> MediaResult:
        params = dict(request.params)
        timeout = _io.pop_number(params, "timeout", 900)
        wait = params.pop("wait", True)
        if not isinstance(wait, bool):
            msg = "wait must be a boolean"
            raise BackendError(msg)
        if "dim" in params:
            if "ratio" in params:
                msg = "Choose dim or ratio"
                raise BackendError(msg)
            dim = params.pop("dim")
            width, height = _io.parse_size(dim.replace(":", "x") if isinstance(dim, str) else dim)
            divisor = math.gcd(width, height)
            params["ratio"] = f"{width // divisor}:{height // divisor}"
        try:
            args = self.build(request, params)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError) as exc:
            msg = f"{self.name}: {exc}"
            raise BackendError(msg) from None
        if request.dry_run:
            return self.dry_run_result(request, self.exe, args)
        data = self.submit(args)
        try:
            ids = self.ids(data, request)
            if ids:
                return self._collect(request, ids, timeout if wait else None, data)
            if self.name == "pika" and ("quote" in data or "request_id" in data):
                return MediaResult(self.name, request.operation, raw=compact(data))
            items = self.items(data, "", request.operation)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError) as exc:
            msg = f"{self.name}: {exc}. Answer: {compact(data)}. {_http.MAYBE_ACCEPTED}"
            raise BackendError(msg) from None
        if not items:
            msg = f"{self.name} returned no job ID: {compact(data)}. {_http.MAYBE_ACCEPTED}"
            raise BackendError(msg)
        files, urls = _io.save_media(items, request)
        return MediaResult(self.name, request.operation, files, urls, raw=compact(data))

    def query(self, job_id: str, *, output: Path | None = None, overwrite: bool = False) -> MediaResult:
        op, _, value = job_id.partition(":")
        ids = value.split(",")
        if op not in self.operations or any(not item.strip() or item.startswith("-") for item in ids):
            msg = f"Invalid {self.name} job_id: {job_id}"
            raise BackendError(msg)
        request = MediaRequest(op, self.name, output=output, overwrite=overwrite)
        return self._collect(request, ids, 0, {})

    def _staging_folder(self) -> Path:
        """Keep child downloads alive until save_media publishes them."""
        return Path(self._downloads.enter_context(TemporaryDirectory()))

    def _collect(self, request: MediaRequest, ids: list[str], timeout: float | None, data: Data) -> MediaResult:
        op = request.operation
        ids = list(dict.fromkeys(ids))
        token = f"{op}:{','.join(ids)}"

        def pending() -> MediaResult:
            return MediaResult(self.name, op, job_id=redact(token), raw=compact(data))

        if timeout is None:
            return pending()
        answers: dict[str, Data] = {}
        if self.batch_status:
            ids = [",".join(ids)]

        def check() -> list[str | Path] | None:
            for job in ids:
                if job in answers:
                    continue
                reply = _http.retry_read(partial(self.lookup, job, op))
                if (body := completed(reply)) is not None:
                    answers[job] = body
            if len(answers) != len(ids):
                return None
            items = []
            for job in ids:
                found = self.items(answers[job], job, op)
                if not found:
                    msg = f"No media for {job}: {compact(answers[job])}"
                    raise BackendError(msg)
                items.extend(found)
            return items

        with _io.recover(token), ExitStack() as self._downloads:
            try:
                items = _http.poll(check, timeout=timeout, interval=5)
                if items is None:
                    return pending()
                files, urls = _io.save_media(items, request, job_id=token)
            except (BackendError, ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as exc:
                if isinstance(exc, BackendError) and token in str(exc):
                    raise
                msg = f"Job {token}: {exc}"
                raise BackendError(msg) from None
            return MediaResult(self.name, op, files, urls, raw=compact({"jobs": answers}))
