# this_file: tests/test_api.py
"""The contract: validation, the registry table and request building."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import httpx
import pytest

import twat_genai
from twat_genai import Backend, BackendError, MediaResult, api, generate, get_backend, list_backends, list_models, query
from twat_genai.backends import registry


class Recorder(Backend):
    """Stores the request it was given."""

    name = "recorder"
    route = "local"
    operations = frozenset({"t2i", "i2i"})
    request = None

    def models(self):
        return [{"id": "tape"}]

    def generate(self, request):
        type(self).request = request
        return MediaResult(self.name, request.operation)


@pytest.fixture
def recorder(monkeypatch):
    monkeypatch.setitem(
        registry.BACKENDS, "recorder", registry.BackendSpec("unused:Unused", "local", Recorder.operations)
    )
    monkeypatch.setattr(api, "get_backend", lambda name: Recorder())
    Recorder.request = None
    return Recorder


@pytest.mark.parametrize("name", sorted(registry.BACKENDS))
def test_registry_when_class_is_imported_then_table_matches_it(name, wire, monkeypatch):
    if name == "arliai":
        monkeypatch.setenv("ARLIAI_API_KEY", "test-token")
        wire.handler = lambda request: httpx.Response(200, json=[{"title": "test"}])
    if name == "pollinations":
        wire.handler = lambda request: httpx.Response(200, json=[{"name": "flux", "output_modalities": ["image"]}])
    catalogues = {
        "heygen": {"styles": [{"style_id": "demo"}]},
        "higgsfield": {"items": [{"id": "demo", "output_type": "image"}]},
        "kling": {"ok": True, "body": {"availableModels": {"text_to_image": {"models": [{"model": "demo"}]}}}},
        "magnific": {"models": [{"slug": "demo"}]},
        "pika": [{"name": "create-image", "parameters": [{"name": "model", "choices": ["demo"]}]}],
        "pika-api": [{"name": "media-submit-demo", "path": "/v1/media/demo/text-to-image"}],
        "pixverse": {"models": ["demo"]},
        "pollo": {"models": [{"id": "demo"}]},
        "pollo-cli": {"models": [{"id": "demo"}]},
        "runway": {"availableModels": ["demo"]},
        "tobyflow": {"provider_models": [{"value": "demo", "provider": "flow", "media_type": "image"}]},
    }
    if name in catalogues:
        monkeypatch.setenv("TOBYFLOW_MCP_KEY", "test-token")
        monkeypatch.setattr("shutil.which", lambda exe: exe)
        monkeypatch.setattr(
            "twat_genai.backends._mcp._execute",
            lambda args, **kw: subprocess.CompletedProcess(args, 0, json.dumps(catalogues[name]), ""),
        )
        assert list_models(name)[0]["id"].startswith("demo")
    backend, spec = get_backend(name), registry.BACKENDS[name]
    assert (backend.name, backend.route, backend.operations) == (name, spec.route, spec.operations)
    assert all(model["id"] for model in backend.models()), "every model needs an id"


def test_list_backends_when_filtered_then_only_matching():
    assert [entry["name"] for entry in list_backends()] == sorted(registry.BACKENDS)
    video = {entry["name"]: entry for entry in list_backends("t2v")}
    assert set(video) == {name for name, spec in registry.BACKENDS.items() if "t2v" in spec.operations}
    assert video["chutes"] == {"name": "chutes", "route": "api", "operations": ["t2i", "i2i", "t2v", "i2v"]}
    with pytest.raises(BackendError, match="Unknown operation"):
        list_backends("t2x")


def test_get_backend_when_unknown_then_error_lists_names():
    with pytest.raises(BackendError, match=", ".join(sorted(registry.BACKENDS))):
        get_backend("nope")


@pytest.mark.parametrize(
    ("operation", "prompt", "backend", "message"),
    [
        ("t2x", "a", "recorder", "Unknown operation"),
        ("t2i", "a", "nope", "Unknown backend"),
        ("t2v", "a", "recorder", "does not support t2v; it supports: i2i, t2i"),
        ("t2i", " \n", "recorder", "prompt is empty"),
        ("i2i", "a", "recorder", "at least one input image"),
    ],
)
def test_generate_when_invalid_then_backend_is_not_called(recorder, operation, prompt, backend, message):
    with pytest.raises(BackendError, match=message):
        generate(operation, prompt, backend=backend)
    assert recorder.request is None


def test_generate_when_valid_then_request_is_normalised(recorder):
    generate("i2i", "a", backend="recorder", images="one.png", output="out", model="m", dry_run=True, seed=3)
    request = recorder.request
    assert request.images == ("one.png",), "a single string is one image, not characters"
    assert (request.output, request.model, request.dry_run) == (Path("out"), "m", True)
    assert dict(request.params) == {"seed": 3}
    generate("i2i", "a", backend="recorder", images=[Path("a.png"), "b.png"])
    assert recorder.request.images == ("a.png", "b.png")


def test_generate_when_output_exists_then_refused_before_paying(recorder, tmp_path):
    taken = tmp_path / "taken.png"
    taken.write_bytes(b"old")
    with pytest.raises(BackendError, match="Output exists"):
        generate("t2i", "a", backend="recorder", output=taken)
    assert recorder.request is None
    generate("t2i", "a", backend="recorder", output=taken, overwrite=True)
    assert recorder.request is not None


def test_generate_when_output_folder_is_impossible_then_refused_before_paying(recorder, tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(BackendError, match="Cannot create output folder"):
        generate("t2i", "a", backend="recorder", output=tmp_path / "file" / "x.png")
    assert recorder.request is None


def test_list_models_and_query(recorder):
    assert list_models("recorder") == [{"id": "tape"}]
    with pytest.raises(BackendError, match="no resumable jobs"):
        query("recorder", "42")


def test_package_when_imported_then_exports_exist():
    assert all(hasattr(twat_genai, name) for name in twat_genai.__all__)


def test_version_when_built_then_semver_and_not_a_placeholder():
    assert re.fullmatch(r"\d+\.\d+\.\d+([a-zA-Z0-9.+-]*)", twat_genai.__version__)
    assert twat_genai.__version__ != "0.0.0"


def test_dry_run_when_key_known_then_redacted(monkeypatch):
    from twat_genai.backends import _io

    monkeypatch.setenv("OPENAI_API_KEY", "my-secret")
    key = _io.api_key("OPENAI_API_KEY")
    request = twat_genai.MediaRequest("t2i", "test")
    raw = Recorder().dry_run_result(request, f"https://host/{key}", [{"key": key}]).raw
    assert raw == {"dry_run": True, "url": "https://host/***", "payload": [{"key": "***"}]}
    assert str(BackendError(f"echo {key}")) == "echo ***"


def test_query_when_options_given_then_forwarded(recorder, monkeypatch):
    def lookup(self, job_id, *, output, overwrite):
        assert (job_id, output, overwrite) == ("42", Path("result.png"), True)
        return MediaResult("recorder", "t2i", job_id=job_id)

    monkeypatch.setattr(recorder, "query", lookup)
    assert query("recorder", "42", output="result.png", overwrite=True).job_id == "42"


@pytest.mark.parametrize("name", ["images", "mask", "tail", "tail_frame", "mask_image", "tail_image"])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_generate_when_output_aliases_input_then_refused(recorder, tmp_path, name, alias):
    source = tmp_path / "input.png"
    source.write_bytes(b"keep")
    target = tmp_path / "out.png"
    if alias == "symlink":
        target.symlink_to(source)
    elif alias == "hardlink":
        target.hardlink_to(source)
    else:
        target = source
    inputs = {"images": ["https://cdn.test/a", source]} if name == "images" else {name: str(source)}
    with pytest.raises(BackendError, match="same file"):
        generate("t2i", "test", backend="recorder", output=target, overwrite=True, **inputs)
    assert recorder.request is None
    assert target.read_bytes() == b"keep"


def test_query_when_output_exists_then_no_backend(recorder, tmp_path):
    target = tmp_path / "result.png"
    target.touch()
    with pytest.raises(BackendError, match="Output exists"):
        query("recorder", "42", output=target)


@pytest.mark.parametrize("backend", ["arliai", "pollinations", "poe", "quotio-gpt", "quotio-nano"])
def test_query_when_backend_has_no_jobs_then_fails_offline(backend, wire):
    with pytest.raises(BackendError, match="no resumable jobs"):
        query(backend, "42")
    assert not wire.requests


@pytest.mark.parametrize(
    ("backend", "key", "job_id", "state"),
    [
        ("modelslab", "MODELSLAB_API_KEY", "i2i:42", "processing"),
        ("quotio-grok", "QUOTIO_API_KEY", "i2v:job-1", "pending"),
    ],
)
def test_query_when_pending_then_one_check_and_no_overwrite(backend, key, job_id, state, wire, monkeypatch, tmp_path):
    target = tmp_path / "existing.png"
    target.write_bytes(b"keep")
    monkeypatch.setenv(key, "test-secret")
    wire.handler = lambda request: httpx.Response(200, json={"status": state})
    with pytest.raises(BackendError, match="Output exists"):
        query(backend, job_id, output=target)
    assert not wire.requests
    result = query(backend, job_id, output=target, overwrite=True)
    assert (result.job_id, result.files, result.operation) == (job_id, (), job_id.split(":")[0])
    assert len(wire.requests) == 1
    assert target.read_bytes() == b"keep"


@pytest.mark.parametrize("nested", [False, True])
def test_generate_when_arbitrary_param_aliases_output_then_no_dispatch(recorder, tmp_path, nested):
    source = tmp_path / "ref.png"
    source.write_bytes(b"keep")
    target = tmp_path / "out.png"
    target.hardlink_to(source)
    reference = [{"frames": [["x" * 5000, "https://cdn.test/a", source]]}] if nested else str(source)
    with pytest.raises(BackendError, match="same file"):
        generate("t2i", "a", backend="recorder", reference_image=reference, output=target, overwrite=True)
    assert recorder.request is None


@pytest.mark.parametrize(
    ("backend", "operation", "key", "answer"),
    [
        ("modelslab", "t2i", "MODELSLAB_API_KEY", {"status": "processing", "id": "job-7"}),
        ("quotio-grok", "t2v", "QUOTIO_API_KEY", {"request_id": "job-7"}),
    ],
)
@pytest.mark.parametrize("lookup", [False, True])
def test_queued_job_when_interrupted_then_log_id(wire, monkeypatch, backend, operation, key, answer, lookup, warnings):
    monkeypatch.setenv(key, "test-secret")
    job_id = f"{operation}:job-7"

    def respond(req):
        if lookup or len(wire.requests) > 1:
            raise KeyboardInterrupt
        return httpx.Response(200, json=answer)

    wire.handler = respond
    with pytest.raises(KeyboardInterrupt):
        if lookup:
            query(backend, job_id)
        else:
            generate(operation, "cat", backend=backend)
    assert job_id in "".join(warnings)
    assert len(wire.requests) == (1 if lookup else 2)


def test_generate_when_interrupted_saving_then_log_remaining_urls(wire, monkeypatch, warnings, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    urls = [f"https://cdn.example/box{i}.png?sig=" + "a" * 2500 for i in range(2)]

    def respond(req):
        if req.method == "GET":
            raise KeyboardInterrupt
        return httpx.Response(200, json={"data": [{"url": url} for url in urls]})

    wire.handler = respond
    with pytest.raises(KeyboardInterrupt):
        generate("t2i", "cat", backend="openai")
    assert all(url in "".join(warnings) for url in urls)
    assert not list(tmp_path.iterdir())


def test_generate_when_python_param_named_prompt_file_then_validate_and_pass_through(recorder, tmp_path):
    source = tmp_path / "input.txt"
    source.touch()
    with pytest.raises(BackendError, match="same file"):
        generate("t2i", "test", backend="recorder", prompt_file=[source], output=source, overwrite=True)
    generate("t2i", "test", backend="recorder", prompt_file=[source])
    assert recorder.request.params == {"prompt_file": [source]}
