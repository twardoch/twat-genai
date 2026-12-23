# this_file: tests/conftest.py
"""Offline fixtures: no test can open a connection, wait, or see a real API key.

They cannot stop a child process: a test for a backend that runs a CLI must replace the
function that starts it.
"""

from __future__ import annotations

import socket
from collections.abc import Callable
from io import BytesIO

import httpx
import pytest

from twat_genai.backends import _http

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels" * 4
KEYS = (
    "FAL_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "CHUTES_API_KEY",
    "CHUTES_API_TOKEN",
    "TWAT_GENAI_LORA_LIB",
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


@pytest.fixture(autouse=True)
def wire(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Wire:
    """Isolate each test from the network, the clock, real keys and the working directory."""
    recorder = Wire()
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
