# this_file: src/twat_genai/service.py
"""Specialist MCP tools outside the four generation operations."""

import json
import math
from pathlib import Path

from twat.common.files import atomic_output, check_output

from twat_genai.backends.base import BackendError

SERVICES = ("heygen", "higgsfield", "magnific", "runway", "runway2", "pollo", "pika", "pika2", "pika-api")


def service(
    service: str,
    action: str,
    tool: str | None = None,
    params: str | None = None,
    dry_run: bool = False,
    save_response: Path | None = None,
    timeout: float = 120,
    verbose: bool = False,  # noqa: ARG001
) -> None:
    """List tools, inspect schema TOOL, or run an exact TOOL once (may spend credits)."""
    from twat_genai.backends import _mcp
    from twat_genai.backends._mcp_results import COMPLETED, states_of
    from twat_genai.backends._secrets import compact

    if service not in SERVICES:
        msg = f"Unknown service. Choose from {', '.join(SERVICES)}"
        raise BackendError(msg)
    if not 0 < timeout < math.inf:
        msg = "timeout must be positive and finite"
        raise BackendError(msg)
    conflict = f"{save_response} already exists. Choose a new --save_response path"
    if save_response and not dry_run:
        try:
            check_output(save_response)
        except FileExistsError:
            raise FileExistsError(conflict) from None
    failed = False
    exe = "mcx-" + service
    result: object
    if action == "tools" and tool is None:
        result = [exe, "--list", "--json"] if dry_run else _mcp.tools(exe)
    elif action == "schema" and tool:
        result = [exe, "--list", "--json"] if dry_run else _mcp.schema(exe, tool)
    elif action == "run" and tool and not tool.startswith("-"):
        text = params if params is not None else "{}"
        if not text.lstrip().startswith("{"):
            text = Path(text).expanduser().read_text(encoding="utf-8")
        values = json.loads(text)
        if not isinstance(values, dict):
            msg = "params must be a JSON object or a file containing one"
            raise BackendError(msg)
        if dry_run:
            result = _mcp.command(exe, tool, values)
        else:
            args = _mcp.checked(exe, _mcp.schema(exe, tool, exact=True), values)
            result = _mcp.run(args, kind="result", timeout=timeout, paid=True)
            failed = bool(result.get("command_error")) or any(
                state.outcome == "failed" for state in states_of(result, COMPLETED)
            )
    else:
        msg = "Use tools, schema TOOL or run TOOL"
        raise BackendError(msg)
    output = json.dumps(compact(result, shorten=False), ensure_ascii=False, indent=2)
    print(output, flush=True)
    if save_response and not dry_run:
        try:
            with atomic_output(save_response) as temp:
                temp.write_text(output + "\n", encoding="utf-8")
        except FileExistsError:
            raise FileExistsError(conflict) from None
    if failed:
        msg = f"{service} {tool} failed. The printed reply has the reason and any job ID"
        raise BackendError(msg)
