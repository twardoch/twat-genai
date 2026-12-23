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
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

from loguru import logger

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp_jobs import collect
from twat_genai.backends._mcp_process import execute as _execute
from twat_genai.backends._mcp_results import SIGNED_OUT, Kind, decode, job_ids, media, refused, selected
from twat_genai.backends._mcp_results import Data as Data  # noqa: PLC0414 - exported for adapters
from twat_genai.backends._secrets import compact, redact_reply
from twat_genai.backends.base import Backend, BackendError, MediaRequest, MediaResult, Operation, Route


def _text(value: bytes | str | None) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else value or ""


def run(args: list[str], *, kind: Kind, timeout: float = 120, paid: bool = False, stdin: Data | None = None) -> Data:
    """Never replay a command, even when shutdown hangs after a complete answer."""
    if kind not in ("listing", "preparation", "result"):
        msg = f"Unknown account reply kind: {kind}"
        raise ValueError(msg)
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
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if exe == "mcx-tobyflow":
        auth = _io.api_key("TOBYFLOW_MCP_AUTH", "TOBYFLOW_MCP_KEY")
        env["TOBYFLOW_MCP_AUTH"] = env.get("TOBYFLOW_MCP_AUTH") or f"Bearer {auth}"
    problem = ""
    try:
        result = _execute(
            args,
            timeout=_http.remaining(timeout),
            env=env,
            input=json.dumps(stdin).encode() if stdin is not None else None,
        )
        out, err = _text(result.stdout), _text(result.stderr)
        if result.returncode:
            problem = f"exited {result.returncode}"
    except KeyboardInterrupt:
        if paid:
            logger.warning(_http.MAYBE_ACCEPTED)
        raise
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
    error_type: type[BackendError] = _http.ReadError
    try:
        data = decode(out, exe, kind=kind)
        if kind == "preparation" and (problem or SIGNED_OUT.search(err)):
            raise BackendError(err or problem)
        if not problem or (problem == "timed out" and data):
            return data
        if kind == "result" and data:
            return {**data, "command_error": redact_reply(err or problem)}
    except BackendError:
        problem = problem or "reported an error"
        error_type = BackendError
    except (ValueError, TypeError, KeyError, AttributeError):
        problem = problem or "returned an error or invalid JSON"
    detail = redact_reply(f"{out}\n{err}".strip())
    if SIGNED_OUT.search(detail):
        error_type = BackendError
    message = f"{exe} {problem}: {detail}"
    if paid:
        message += f"\n{_http.MAYBE_ACCEPTED}"
    raise error_type(message)


def reference(
    request: MediaRequest, upload: Callable[[str], str], arguments: Callable[[str | None], list[str]]
) -> list[str]:
    """Validate arguments with a local placeholder before uploading a reference."""
    _io.check_image_count(request, 1)
    if not request.images:
        return arguments(None)
    image = request.images[0]
    if image.startswith("https://"):
        return arguments(image)
    if _io.is_url(image):
        msg = "Use an HTTPS image reference"
        raise BackendError(msg)
    preview = arguments(image)
    if request.dry_run:
        _io.image_file(image)
        return preview
    return arguments(upload(image))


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
    rows = run([exe, "--list", "--json"], kind="listing").get("items")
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
    return selected(matches[0])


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
        if key in values:
            selected(field)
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
    status_rows: ClassVar[str] = ""
    completed_states: ClassVar[frozenset[str]]
    submit_timeout: ClassVar[float] = 120
    _downloads: ExitStack
    _failures: list[str]

    @abstractmethod
    def build(self, request: MediaRequest, params: Data) -> list[str]:
        """Do any free preparation, returning the sole generation command."""

    def submit(self, args: list[str], timeout: float = 120) -> Data:
        return run(args, paid=True, timeout=timeout, kind="result")

    def lookup(self, job: str, operation: Operation) -> Data:  # noqa: ARG002
        return run(command(self.exe, self.status_tool, {self.status_field: job}), kind="result")

    def plain_id(self, job: str) -> str:
        """Return the ID as the provider writes it in replies, without local markers."""
        return job

    def ids(self, data: Data, request: MediaRequest) -> list[str]:  # noqa: ARG002
        return job_ids(data)

    def items(self, data: Data, job: str, operation: Operation) -> list[str | Path]:  # noqa: ARG002
        return [*media(data)]

    def generate(self, request: MediaRequest) -> MediaResult:
        params = dict(request.params)
        timeout = _io.pop_number(params, "timeout", 900)
        limit = _io.pop_number(params, "submit_timeout", self.submit_timeout)
        if not limit or isinstance(request.params.get("submit_timeout"), bool):
            msg = "submit_timeout must be positive"
            raise BackendError(msg)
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
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, OSError) as exc:
            msg = f"{self.name}: {exc}"
            raise BackendError(msg) from None
        if request.dry_run:
            return self.dry_run_result(request, self.exe, args)
        data = self.submit(args, max(limit, self.submit_timeout))
        try:
            ids = self.ids(data, request)
            if not ids and self.name == "pika" and ("quote" in data or "request_id" in data) and not refused(data):
                return MediaResult(self.name, request.operation, raw=compact(data))
            return self._collect(request, ids, timeout if wait else None, data)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, OSError) as exc:
            msg = f"{self.name}: {exc}. Answer: {compact(data)}. {_http.MAYBE_ACCEPTED}"
            raise BackendError(msg) from None

    def query(self, job_id: str, *, output: Path | None = None, overwrite: bool = False) -> MediaResult:
        op, _, value = job_id.partition(":")
        ids = value.split(",")
        if op not in self.operations or any(
            not item.partition("#saved=")[0].strip() or item.startswith("-") for item in ids
        ):
            msg = f"Invalid {self.name} job_id: {job_id}"
            raise BackendError(msg)
        request = MediaRequest(op, self.name, output=output, overwrite=overwrite)
        return self._collect(request, ids, 0, {})

    def _staging_folder(self) -> Path:
        """Keep child downloads alive until save_media publishes them."""
        return Path(self._downloads.enter_context(TemporaryDirectory()))

    def _collect(self, request: MediaRequest, ids: list[str], timeout: float | None, data: Data) -> MediaResult:
        ids = list(dict.fromkeys(ids))
        token = f"{request.operation}:{','.join(ids)}" if ids else None
        self._failures = []
        with _io.recover(token), ExitStack() as self._downloads:
            try:
                return collect(self, request, token, ids, timeout, data)
            except (BackendError, ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as exc:
                msg = f"Job {token}: {exc}" if token else f"{self.name}: {exc}"
                raise BackendError(msg) from None
