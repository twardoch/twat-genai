# this_file: tests/test_mcp_accounts.py
"""Plan tools and the separately billed Pika API, with synthetic catalogues."""

import json
import subprocess
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tests.conftest import PNG, Wire
from twat_genai import BackendError, MediaRequest
from twat_genai.backends import _mcp
from twat_genai.backends.pika import PikaAPIBackend, PikaBackend
from twat_genai.backends.pollo import PolloBackend
from twat_genai.backends.runway import RunwayBackend

IMAGE = "https://media.test/ref.png"
OUTPUT = "https://media.test/result.png"
PROMPT = "a lion; $(foo)"
PATHS = {"t2i": "text-to-image", "i2i": "image-to-image", "t2v": "text-to-video", "i2v": "image-to-video"}


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[list[str]]]:
    monkeypatch.setattr(_mcp.shutil, "which", lambda exe: exe)

    def install(*answers: Any) -> list[list[str]]:
        calls = []

        def execute(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, json.dumps(answers[len(calls) - 1]), "")

        monkeypatch.setattr("twat_genai.backends._mcp._execute", execute)
        return calls

    return install


@pytest.mark.parametrize("op", PATHS)
@pytest.mark.parametrize(
    "backend", [PikaBackend(), PikaAPIBackend(), PolloBackend(), RunwayBackend()], ids=lambda b: b.name
)
def test_account_generation(
    op: str, backend: _mcp.CLIBackend, replies: Callable[..., list[list[str]]], wire: Wire
) -> None:
    image, ref = op.endswith("i"), op.startswith("i")
    kind = "image" if image else "video"
    request = MediaRequest(op, PROMPT, (IMAGE,) if ref else ())
    tool = f"generate-{kind}"
    fields = {"prompt": PROMPT}
    extra = []
    path = None
    match backend.name:
        case "pika":
            tool = f"create-{kind}"
            if ref:
                fields["image_urls" if image else "image_url"] = [IMAGE] if image else IMAGE
            query = ["get-job", "--job-id"]
        case "pika-api":
            model = "google/gemini-3.1-flash-image" if image else "bytedance/seedance-2.5"
            path = f"/v1/media/{model}/{PATHS[op]}"
            tool = "media-submit-real-model"
            if ref:
                fields["images" if image else "first_frame_url"] = [IMAGE] if image else IMAGE
            query = ["media-job-status", "--job-id"]
        case "pollo":
            tool = "pollo--" + tool
            if ref:
                fields["images" if image else "image"] = [IMAGE] if image else IMAGE
            fields = {
                "brand": "openai" if image else "bytedance",
                "model": "gpt-image-2-5" if image else "seedance-2-5",
                "input": fields,
            }
            query = ["pollo--get-generation-status", "--task-id"]
            extra = [{"credit": {"availableCredits": 5}}, {"discountCost": 5}]
        case "runway":
            fields = {"prompt_text": PROMPT}
            if ref:
                fields["reference_images" if image else "start_frame"] = (
                    [{"url": IMAGE, "tag": "ref1"}] if image else {"url": IMAGE}
                )
            query = ["get-task", "--id"]
    argv = [backend.exe, "--json"]
    flags = []
    for name, value in fields.items():
        flags.extend(["--" + name.replace("_", "-"), value if isinstance(value, str) else json.dumps(value)])
    declaration = {"name": tool, "path": path, "parameters": [{"name": k.replace("_", "-")} for k in fields]}
    calls = replies(
        [declaration],
        *extra,
        {"structuredContent": {"taskId": "abc"}},
        {"content": [{"type": "text", "text": json.dumps({"status": "completed", "outputs": [OUTPUT]})}]},
    )
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    result = backend.generate(request)
    expected = [[backend.exe, "--list", "--json"]]
    if extra:
        expected.extend(
            [[*argv, "pollo--account-status"], [*argv, "pollo--estimate-generation-cost", *flags, "--type", kind]]
        )
    assert calls == [*expected, [*argv, tool, *flags], [*argv, *query, "abc"]]
    assert result.files[0].read_bytes() == PNG and result.urls == (OUTPUT,)


@pytest.mark.parametrize(
    "backend", [PikaBackend(), PikaAPIBackend(), PolloBackend(), RunwayBackend()], ids=lambda b: b.name
)
def test_account_dry_run_never_starts_discovery_or_upload(backend: _mcp.CLIBackend, png_file: str, wire: Wire) -> None:
    result = backend.generate(MediaRequest("i2i", "paint", (png_file,), dry_run=True))
    assert "paint" in str(result.raw["payload"]) and not wire.requests


@pytest.mark.parametrize("cost", [6, -1, "nan", "inf"])
def test_pollo_credit_check_before_submission(cost: float | str, replies: Callable[..., list[list[str]]]) -> None:
    calls = replies(
        [{"name": "pollo--generate-image", "parameters": [{"name": k} for k in ["brand", "model", "input"]]}],
        {"credit": {"availableCredits": 5}},
        {"discountCost": cost},
    )
    with pytest.raises(BackendError, match="credit"):
        PolloBackend().generate(MediaRequest("t2i", "paint"))
    assert len(calls) == 3


def test_pika_api_missing_schema_does_not_guess_tool(replies: Callable[..., list[list[str]]]) -> None:
    calls = replies([{"name": "media-submit-other", "path": "/v1/media/other/text-to-image"}])
    with pytest.raises(BackendError, match="model"):
        PikaAPIBackend().generate(MediaRequest("t2i", "paint"))
    assert calls == [["mcx-pika-api", "--list", "--json"]]


@pytest.mark.parametrize(
    "backend", [PikaBackend(), PikaAPIBackend(), PolloBackend(), RunwayBackend()], ids=lambda b: b.name
)
def test_account_upload(
    backend: _mcp.CLIBackend, replies: Callable[..., list[list[str]]], png_file: str, wire: Wire
) -> None:
    put = "https://media.test/upload"
    header = {"Content-Type": "image/png"}
    wire.handler = lambda request: httpx.Response(200, headers={"etag": '"abc"'})
    expected = []
    match backend.name:
        case "pika" | "pika-api":
            calls = replies(
                {
                    "upload_url": put,
                    "headers": header,
                    "method": "PUT",
                    "max_bytes": len(PNG),
                    "media_url": IMAGE,
                    "url": IMAGE,
                }
            )
            expected = [["prepare-upload", "--filename", "input.png"] if backend.name == "pika" else ["media-upload"]]
            expected[0].extend(["--content-type", "image/png", "--size-bytes", str(len(PNG))])
        case "pollo":
            calls = replies({"sign": put, "uploadKey": "test-key"}, {"accessURL": IMAGE})
            expected = [
                [
                    "pollo--upload-image",
                    "--browser-upload",
                    "true",
                    "--filename",
                    "input.png",
                    "--content-type",
                    "image/png",
                    "--type",
                    "image",
                ],
                ["pollo--upload-image", "--upload-key", "test-key"],
            ]
        case "runway":
            uid = "12345678-9abc-4def-8123-456789012345"
            calls = replies(
                {"content": [{"type": "text", "text": f'uploadId: {uid}\ncurl -X PUT "{put}"'}]}, {"assetUrl": IMAGE}
            )
            expected = [
                ["init-upload", "--filename", "input.png", "--file-size", str(len(PNG)), "--mime-type", "image/png"],
                ["complete-upload", "--upload-id", uid, "--parts", json.dumps([{"partNumber": 1, "etag": "abc"}])],
            ]
    assert backend._upload(png_file) == IMAGE
    assert calls == [[backend.exe, "--json", *parts] for parts in expected]
    assert len(wire.requests) == 1 and wire.sent("PUT")[0].content == PNG


def test_runway_models_exclude_identity_and_expand_groups(replies: Callable[..., list[list[str]]]) -> None:
    calls = replies({"availableModels": {"image": ["test"], "video": [{"id": "other"}]}, "email": "private"})
    rows = RunwayBackend().models()
    assert [row["id"] for row in rows] == ["test", "other"] and "private" not in str(rows)
    assert calls == [["mcx-runway2", "--json", "whoami"]]


@pytest.mark.parametrize(
    "backend", [PikaBackend(), PikaAPIBackend(), PolloBackend(), RunwayBackend()], ids=lambda b: b.name
)
def test_account_rejects_http_in_dry_run(backend: _mcp.CLIBackend) -> None:
    with pytest.raises(BackendError, match="HTTPS"):
        backend.generate(MediaRequest("i2i", "paint", ("http://insecure.test/ref",), dry_run=True))


def test_pika_quote_never_polls_or_resubmits(replies: Callable[..., list[list[str]]]) -> None:
    quote = {"request_id": "r1", "quote": {"credits": 30}}
    calls = replies([{"name": "create-image", "parameters": [{"name": "prompt"}]}], quote)
    result = PikaBackend().generate(MediaRequest("t2i", "paint"))
    assert result.raw == quote and not result.files and not result.job_id
    assert len(calls) == 2


def test_pika_upload_obeys_server_limit(replies: Callable[..., list[list[str]]], png_file: str, wire: Wire) -> None:
    replies({"method": "PUT", "max_bytes": 1})
    with pytest.raises(BackendError, match="limit"):
        PikaBackend()._upload(png_file)
    assert not wire.requests
