# this_file: tests/test_account_commands.py
"""Replay each account's real command sequence, changing one answer at a time."""

import json
import subprocess
from copy import deepcopy
from typing import Any

import httpx
import pytest

from tests.conftest import Wire
from tests.test_tobyflow import CATALOGUE, RUNNERS
from twat_genai import BackendError, generate
from twat_genai.backends import _mcp

URL = "https://media.test/ref.png"
PUT = {"upload_url": URL, "method": "PUT", "max_bytes": 1000, "headers": {}, "url": URL, "media_url": URL}
CREDIT = {"credit": {"availableCredits": 5}}
PRICE = {"discountCost": 1}
FAILED = {"status": "failed", "reason": "policy"}


def schema(name: str, *fields: str) -> tuple:
    row = {
        "name": name,
        "parameters": [{"name": field} for field in fields],
        "path": "/v1/media/google/gemini-3.1-flash-image/image-to-image",
    }
    return ([{"name": "other", **FAILED}, row], row, row["parameters"][0])


ARGUMENT = {"name": "aspect_ratio"}
MODEL = {"model": "demo", "arguments": [ARGUMENT, {"name": "unused", **FAILED}]}
GROUP = {"defaultModel": "demo", "models": [{"model": "other", **FAILED}, MODEL]}
KLING = {"ok": True, "body": {"availableModels": {"image_to_image": GROUP}}}
MODE = {"type": "image2image", "fields": [{"name": "prompt"}, {"name": "images", "type": "array"}]}
PIX = {"parameters": {"prompt": {"flag": "--prompt"}, "images": {"flag": "--images"}}}
FLOW = CATALOGUE["provider_models"][0]

# Each route ends in its only paid command. For listings, name the objects actually used.
ROUTES = {
    "heygen": {
        "heygen--create-asset-upload": {"asset_id": "ref", "upload_url": URL},
        "heygen--complete-asset-upload": {"ok": True},
        "heygen--create-video-from-image": None,
    },
    "higgsfield": {
        "higgsfield--media-upload": {"uploads": [{"media_id": "ref", "upload_url": URL}]},
        "higgsfield--media-confirm": {"ok": True},
        "higgsfield--generate-image": None,
    },
    "higgsfield/url": {"higgsfield--media-import-url": {"media_id": "ref"}, "higgsfield--generate-image": None},
    "kling": {"who_am_i": (KLING, GROUP, MODEL, ARGUMENT), "image_to_image": None},
    "magnific": {
        "magnific--creations-request-upload": {"uploads": [{"directUploadUrl": URL, "path": "one"}]},
        "magnific--creations-finalize-upload": {"creation": {"identifier": "ref"}},
        "magnific--images-generate": None,
    },
    "magnific/url": {"magnific--creations-upload-image": {"identifier": "ref"}, "magnific--images-generate": None},
    "pika": {"--list": schema("create-image", "prompt", "image-urls"), "prepare-upload": PUT, "create-image": None},
    "pika-api": {
        "--list": schema("media-submit-model", "prompt", "images"),
        "media-upload": PUT,
        "media-submit-model": None,
    },
    "pixverse": {
        "capabilities create": ({"capability": PIX}, PIX, PIX["parameters"], PIX["parameters"]["prompt"]),
        "account info": {"credits": {"total": 5}},
        "create image": None,
    },
    "pollo": {
        "--list": schema("pollo--generate-image", "brand", "model", "input"),
        "pollo--upload-image --browser-upload": {"sign": URL, "uploadKey": "key"},
        "pollo--upload-image --upload-key": {"accessURL": URL},
        "pollo--account-status": CREDIT,
        "pollo--estimate-generation-cost": PRICE,
        "pollo--generate-image": None,
    },
    "pollo-cli": {
        "model get": ({"capabilities": [{"type": "other", **FAILED}, MODE]}, MODE, MODE["fields"][0]),
        "generate cost": PRICE,
        "account status": CREDIT,
        "generate create": None,
    },
    "runway": {
        "--list": schema("generate-image", "prompt-text", "reference-images"),
        "init-upload": {"content": [{"type": "text", "text": f'uploadId: {"a" * 36}\ncurl -X PUT "{URL}"'}]},
        "complete-upload": {"assetUrl": URL},
        "generate-image": None,
    },
    "tobyflow": {
        "list-capabilities": (CATALOGUE, FLOW, FLOW["config"], CATALOGUE["api_configs"]["flow"]),
        "list-runners": ([{"online": False, **FAILED}, *RUNNERS], RUNNERS[0]),
        "gen-image": None,
    },
    "tobyflow/oc": {"vexy-flow image": None},
}


def answers(route: str, reply: dict | tuple | None) -> dict[str, Any]:
    if isinstance(reply, tuple):
        selected = {}
        for index in range(1, len(reply)):
            for key, value in (("status", "failed"), ("ok", False), ("error", "policy")):
                listing = deepcopy(reply)
                listing[index][key] = value
                selected[f"selected-{index}-{key}"] = listing[0]
        return selected
    if reply is not None:
        # Leave the usable-looking URL, ID, price or balance intact.
        return {
            "nested": {**reply, "extra": [{"nested": [{"success": False}]}]},
            "items": {**reply, "items": [FAILED]},
            "error": {**reply, "metadata": {"error": "policy"}},
            "text": {"structuredContent": reply, "content": [{"type": "text", "text": '[{"ok":false}]'}]},
            "signed-out": {**reply, "metadata": {"message": "Not signed in"}},
        }
    accepted = {"items": [{"id": "accepted", "project": "book"}]} if route.endswith("/oc") else {"job_id": "accepted"}
    evidence = (
        {"ok": True, "body": {"generationId": "accepted"}} if route == "kling" else {"structuredContent": accepted}
    )
    return {
        "malformed": {**evidence, "content": [{"type": "text", "text": None}]},
        "contradiction": {**evidence, "content": [{"type": "text", "text": json.dumps(FAILED)}]},
        "outer": {**accepted, "success": False, "structuredContent": {"items": []}},
        "invalid-sibling": {**accepted, "structuredContent": {"items": "invalid", "job_id": []}},
        "text": {"isError": True, "content": [{"type": "text", "text": json.dumps(accepted)}]},
    }


@pytest.mark.parametrize(
    ("route", "command", "answer"),
    [
        pytest.param(route, cmd, answer, id=f"{route}-{cmd}-{label}")
        for route, commands in ROUTES.items()
        for cmd, reply in commands.items()
        for label, answer in answers(route, reply).items()
    ],
)
def test_account_commands(
    route: str, command: str, answer: object, monkeypatch: pytest.MonkeyPatch, png_file: str, wire: Wire
) -> None:
    backend, _, variant = route.partition("/")
    op = "i2v" if backend == "heygen" else "i2i"
    commands = ROUTES[route]
    paid = next(reversed(commands))
    calls = []

    def execute(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        name = list(commands)[len(calls)]
        argv = args[2:] if args[1] == "--json" else args[1:]
        assert argv[: len(name.split())] == name.split(), args
        calls.append(name)
        reply = commands[name]
        if isinstance(reply, tuple):
            reply = reply[0]
        return subprocess.CompletedProcess(args, 0, json.dumps(answer if name == command else reply), "")

    monkeypatch.setattr(_mcp, "_execute", execute)
    monkeypatch.setattr(_mcp.shutil, "which", lambda exe: exe)
    monkeypatch.setenv("TOBYFLOW_MCP_KEY", "example-token")
    wire.handler = lambda request: httpx.Response(200, headers={"etag": "abc"})
    image = URL if variant == "url" else png_file
    params = {"kling": {"ratio": "1:1"}, "tobyflow/oc": {"engine": "oc"}}.get(route, {})
    if command != paid:
        with pytest.raises(BackendError):
            generate(op, "cat", backend=backend, images=image, wait=False, **params)
        assert calls[-1] == command and paid not in calls, calls
    else:
        result = generate(op, "cat", backend=backend, images=image, wait=False, **params)
        token = f"{op}:oc:accepted" if variant == "oc" else f"{op}:accepted"
        assert result.job_id and result.job_id.partition("?")[0] == token, result
        assert calls.count(paid) == 1, calls
