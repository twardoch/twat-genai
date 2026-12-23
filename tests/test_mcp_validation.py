# this_file: tests/test_mcp_validation.py
"""Local preflight must precede any reference upload or generation."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tests.conftest import Wire
from twat_genai import BackendError, generate, get_backend
from twat_genai.backends import _mcp
from twat_genai.service import service


@pytest.fixture
def child(monkeypatch: pytest.MonkeyPatch) -> Mock:
    process = Mock()
    monkeypatch.setattr(_mcp, "_execute", process)
    monkeypatch.setattr(_mcp.shutil, "which", lambda exe: exe)
    return process


@pytest.mark.parametrize(
    ("backend", "tool", "fields"),
    [
        ("runway", "generate-image", ["prompt-text", "reference-images"]),
        ("pika", "create-image", ["prompt", "image-urls"]),
        ("pika-api", "media-submit-model", ["prompt", "images"]),
        ("pollo", "pollo--generate-image", ["brand", "model", "input"]),
    ],
)
def test_invalid_request_never_uploads(
    backend: str, tool: str, fields: list[str], child: Mock, png_file: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    declaration = {
        "name": tool,
        "parameters": [{"name": field, "required": True} for field in fields],
        "path": "/v1/media/google/gemini-3.1-flash-image/image-to-image",
    }
    options = {"mistake": True}
    if backend == "pollo":
        declaration["parameters"][0]["choices"] = ["valid"]
        options = {"brand": "mistake", "model": "demo"}
    child.return_value = subprocess.CompletedProcess([], 0, json.dumps([declaration]), "")
    upload = Mock(return_value="https://media.test/ref")
    monkeypatch.setattr(type(get_backend(backend)), "_upload", upload)
    with pytest.raises(BackendError, match=r"mistake|brand"):
        generate("i2i", "test", backend=backend, images=png_file, **options)
    upload.assert_not_called()
    child.assert_called_once()


def test_higgsfield_checks_all_files_before_importing_first(child: Mock) -> None:
    child.return_value = subprocess.CompletedProcess([], 0, '{"media_id":"abc"}', "")
    with pytest.raises(BackendError, match=r"missing\.png"):
        generate("i2i", "test", backend="higgsfield", images=["https://media.test/ref", "missing.png"])
    child.assert_not_called()


@pytest.mark.parametrize("backend", ["higgsfield", "magnific", "heygen"])
def test_invalid_nested_params_precede_upload(backend: str, child: Mock, png_file: str) -> None:
    child.return_value = subprocess.CompletedProcess([], 0, "{}", "")
    with pytest.raises(BackendError, match="serializable"):
        generate("i2v", "test", backend=backend, images=png_file, options=[object()])
    child.assert_not_called()


@pytest.mark.parametrize("source", ["missing.PNG", "subfolder/no-suffix", r"folder\image", "missing.mov"])
@pytest.mark.parametrize("dry", [True, False])
def test_heygen_missing_file_is_not_an_asset(source: str, dry: bool, child: Mock) -> None:
    child.return_value = subprocess.CompletedProcess([], 0, '{"video_id":"job"}', "")
    with pytest.raises(BackendError, match="not found"):
        generate("i2v", "test", backend="heygen", images=source, dry_run=dry, wait=False)
    child.assert_not_called()


@pytest.mark.parametrize("failure", ["timeout", "server"])
def test_reference_upload_failure_never_implies_submission(
    failure: str, child: Mock, wire: Wire, png_file: str
) -> None:
    child.return_value = subprocess.CompletedProcess(
        [], 0, '{"asset_id":"ref","upload_url":"https://media.test/ref"}', ""
    )
    wire.handler = Mock(
        side_effect=httpx.ReadTimeout("slow") if failure == "timeout" else None, return_value=httpx.Response(503)
    )
    with pytest.raises(BackendError) as caught:
        generate("i2v", "test", backend="heygen", images=png_file)
    assert "accepted" not in str(caught.value) and "upload" in str(caught.value).lower()
    assert len(wire.sent("PUT")) == 1
    child.assert_called_once()


@pytest.mark.parametrize("action", ["tools", "schema", "run"])
def test_response_conflict_suggests_only_supported_flags(action: str, child: Mock) -> None:
    path = Path("prior.json")
    path.write_text("previous")
    child.return_value = subprocess.CompletedProcess([], 0, '[{"name":"create"}]', "")
    with pytest.raises(FileExistsError) as caught:
        service("pika", action, None if action == "tools" else "create", save_response=path)
    assert "--overwrite" not in str(caught.value) and "--save_response" in str(caught.value)
    assert path.read_text() == "previous"
    child.assert_not_called()


@pytest.mark.parametrize(
    ("backend", "options"),
    [
        ("pixverse", {"mode": "transition", "images": ["picture.png", "missing.png"]}),
        ("pixverse", {"mode": "extend", "video": "missing.mp4"}),
        ("pixverse", {"mode": "reference", "audios": ["track-id", "missing.wav"]}),
        ("pollo-cli", {"images": ["picture.png", "missing.png"]}),
        ("pollo-cli", {"images": ["picture.png"], "imageTail": "missing.png"}),
    ],
)
def test_native_cli_rejects_bad_local_references(backend: str, options: dict, child: Mock) -> None:
    Path("picture.png").write_bytes(b"test")
    with pytest.raises(BackendError, match="missing"):
        generate("i2v" if "images" in options else "t2v", "test", backend=backend, dry_run=True, **options)
    child.assert_not_called()


@pytest.mark.parametrize("backend", ["pixverse", "heygen"])
def test_valid_asset_id_survives_path_checks(backend: str, child: Mock) -> None:
    result = generate("i2v", "test", backend=backend, images="asset-123", dry_run=True)
    assert "asset-123" in result.raw["payload"]
    child.assert_not_called()


def test_service_late_file_collision_does_not_suggest_overwrite(child: Mock) -> None:
    path = Path("prior.json")

    def discovery(*args: object, **kwargs: object) -> subprocess.CompletedProcess:
        path.write_text("someone else's file")
        return subprocess.CompletedProcess([], 0, '[{"name":"create"}]', "")

    child.side_effect = discovery
    with pytest.raises(FileExistsError) as caught:
        service("pika", "tools", save_response=path)
    assert "--overwrite" not in str(caught.value) and "--save_response" in str(caught.value)
    assert path.read_text() == "someone else's file"
