# this_file: src/twat_genai/backends/_mcp_process.py
"""Bound a single account command even if the client's shutdown hangs."""

import subprocess
import time
from contextlib import ExitStack
from tempfile import TemporaryFile
from typing import BinaryIO

from twat_genai.backends._mcp_results import parse

GRACE_SECONDS = 2.0


def execute(
    args: list[str],
    *,
    env: dict[str, str],
    timeout: float,
    input: bytes | None,  # noqa: A002
) -> subprocess.CompletedProcess[bytes]:
    deadline = time.monotonic() + timeout
    with ExitStack() as stack:
        stdin: BinaryIO | int = subprocess.DEVNULL
        if input is not None:
            # Python 3.12 cannot resume a partial stdin pipe write after a communicate timeout.
            stdin = stack.enter_context(TemporaryFile())
            stdin.write(input)
            stdin.seek(0)
        process = stack.enter_context(
            subprocess.Popen(args, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)  # noqa: S603
        )
        answer = None
        try:
            while True:
                try:
                    out, err = process.communicate(timeout=min(GRACE_SECONDS, deadline - time.monotonic()))
                    return subprocess.CompletedProcess(args, process.returncode, out, err)
                except subprocess.TimeoutExpired as exc:
                    if answer is not None:
                        raise answer from None
                    if time.monotonic() >= deadline:
                        raise
                    try:
                        parse((exc.stdout or b"").decode(), args[0])
                    except ValueError:
                        continue
                    answer = exc
        except BaseException:
            process.kill()
            raise
