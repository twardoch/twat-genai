# this_file: tests/conftest.py
"""Offline fixtures isolate tests from the network, child processes and real keys."""

from __future__ import annotations

import socket
import sys
from collections.abc import Callable
from io import BytesIO

import httpx
import pytest
from loguru import logger

from twat_genai.backends import _http, _secrets

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels" * 4
KEYS = (
    "ARLIAI_API_KEY",
    "ARLIAI_API_TOKEN",
    "MODELSLAB_API_KEY",
    "POE_API_KEY",
    "POLLINATIONS_API_KEY",
    "POLLINATIONS_API_TOKEN",
    "POLLINATIONS_ENTER_API_KEY",
    "QUOTIO_API_KEY",
    "TWAT_QUOTIO_BASE_URL",
    "FAL_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "CHUTES_API_KEY",
    "CHUTES_API_TOKEN",
    "TWAT_GENAI_LORA_LIB",
    "TOBYFLOW_MCP_AUTH",
    "TOBYFLOW_MCP_KEY",
    "TOBYFLOW_RUNNER",
    "TOBYFLOW_DOWNLOADS",
)
Handler = Callable[[httpx.Request], httpx.Response]


class Wire:
    """Routes backend HTTP to ``handler`` and records every request."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.handler: Handler | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert self.handler is not None, f"Unexpected network call: {request.method} {request.url}"
        return self.handler(request)

    def sent(self, method: str) -> list[httpx.Request]:
        """Return the recorded requests with one method."""
        return [request for request in self.requests if request.method == method]


def _refuse(self: socket.socket, address: object) -> None:
    self.close()
    raise AssertionError(f"Test tried to connect to {address}")


# Audit events also cover launchers imported before the fixture patches anything.
_active: Wire | None = None
_LAUNCH = {
    "subprocess.Popen",
    "os.system",
    "os.posix_spawn",
    "os.spawn",
    "os.exec",
    "os.fork",
    "os.forkpty",
    "_winapi.CreateProcess",
}


def _guard_child(event: str, _args: tuple[object, ...]) -> None:
    if _active is None or event not in _LAUNCH:
        return
    raise AssertionError(f"Test tried to start a child process via {event}; mock the launcher")


sys.addaudithook(_guard_child)


@pytest.fixture(autouse=True)
def wire(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Wire:
    """Isolate each test from the network, the clock, real keys and the working directory."""
    _secrets.SECRETS.clear()
    recorder = Wire()
    monkeypatch.setattr(sys.modules[__name__], "_active", recorder)
    transport = httpx.MockTransport(recorder)
    monkeypatch.setattr(_http, "new_client", lambda timeout: httpx.Client(transport=transport, follow_redirects=True))
    monkeypatch.setattr(_http, "sleep", lambda seconds: None)
    monkeypatch.setattr(socket.socket, "connect", _refuse)  # SDKs with their own HTTP client
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    return recorder


@pytest.fixture
def png_file(tmp_path) -> str:
    """Write a file that looks like a PNG and return its path."""
    path = tmp_path / "input.png"
    path.write_bytes(PNG)
    return str(path)


def real_png(width: int, height: int, color: object = "red", mode: str = "RGB") -> bytes:
    """Encode a real image with Pillow."""
    from PIL import Image

    buffer = BytesIO()
    Image.new(mode, (width, height), color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def warnings():
    messages = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink)
