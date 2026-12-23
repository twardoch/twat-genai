# this_file: src/twat_genai/backends/_mcp_process.py
"""Bound a single account command even if the client's shutdown hangs."""

import subprocess
import time

from twat_genai.backends._mcp_results import decode
from twat_genai.backends.base import BackendError

GRACE_SECONDS = 2.0


def execute(
    args: list[str],
    *,
    env: dict[str, str],
    timeout: float,
    input: bytes | None,  # noqa: A002
) -> subprocess.CompletedProcess[bytes]:
    payload = input
    stdin = subprocess.PIPE if payload is not None else subprocess.DEVNULL
    with subprocess.Popen(  # noqa: S603
        args, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
    ) as process:
        deadline = time.monotonic() + timeout
        answer = None
        try:
            while True:
                try:
                    out, err = process.communicate(payload, timeout=min(GRACE_SECONDS, deadline - time.monotonic()))
                    return subprocess.CompletedProcess(args, process.returncode, out, err)
                except subprocess.TimeoutExpired as exc:
                    payload = None  # communicate resumes the original write and accumulates both streams.
                    if answer is not None:
                        raise answer from None
                    if time.monotonic() >= deadline:
                        raise
                    try:
                        decode((exc.stdout or b"").decode(), args[0])
                    except (ValueError, TypeError, KeyError, AttributeError):
                        continue
                    except BackendError:
                        pass  # An explicit refusal is also a complete response.
                    answer = exc
        except BaseException:
            process.kill()
            raise
