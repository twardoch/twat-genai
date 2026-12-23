# this_file: tests/test_tobyflow.py
"""TobyFlow jobs use stdin for image data and may finish in browser storage."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import httpx
import pytest

from tests.conftest import PNG
from twat_genai import BackendError, MediaRequest
from twat_genai.backends.tobyflow import TobyFlowBackend

CATALOGUE = {
    "provider_models": [
        {
            "provider": "flow",
            "media_type": "image",
            "value": "Nano Banana 2.5",
            "config": {
                "generation_resolutions": {"options": [{"value": "2k"}]},
                "thinking_levels": {"options": ["high"]},
                "web_image_ratios": ["4:3"],
                "max_ref_images": {"image": 1},
            },
        },
        {"provider": "flow", "value": "Nano Banana 1", "media_type": "image", "is_default": True},
    ],
    "api_configs": {"flow": {"configs": {}}},
}
RUNNERS = [{"runner_id": "panel", "online": True, "label": "Browser"}]
URL = "https://example.test/flow.png"


def reply(*blocks):
    payload = {"content": [{"type": "text", "text": b if isinstance(b, str) else json.dumps(b)} for b in blocks]}
    return subprocess.CompletedProcess([], 0, json.dumps(payload).encode(), b"")


@pytest.fixture
def child(monkeypatch):
    process = Mock()
    monkeypatch.setattr("twat_genai.backends._mcp._execute", process)
    monkeypatch.setattr("shutil.which", lambda name: name)
    for name in ("TOBYFLOW_MCP_AUTH", "TOBYFLOW_RUNNER", "TOBYFLOW_DOWNLOADS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TOBYFLOW_MCP_KEY", "example-token")
    return process


@pytest.mark.parametrize("operation", ["t2i", "i2i"])
def test_generate_when_queued_then_exact_stdin_and_resume(operation, child, wire):
    child.side_effect = [
        reply(CATALOGUE),
        reply(RUNNERS),
        reply({"job_id": "abc"}),
        reply({"status": "running"}),
        reply({"status": "completed"}, 'GENERATION SUMMARY\n{"result_count":1}', f'IMAGE {{"url":"{URL}"}}'),
    ]
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    request = MediaRequest(
        operation,
        "sun",
        images=(URL,) if operation == "i2i" else (),
        params={"timeout": 0, "dim": "800x600", "thinking": "high"},
    )
    result = TobyFlowBackend().generate(request)
    assert result.job_id.startswith(operation + ":abc") and not result.files
    assert TobyFlowBackend().query(result.job_id, output=Path("sun.png")).files[0].read_bytes() == PNG
    assert [call.args[0] for call in child.call_args_list] == [
        ["mcx-tobyflow", "--json", "list-capabilities"],
        ["mcx-tobyflow", "--json", "list-runners"],
        ["mcx-tobyflow", "--json", "gen-image", "--stdin"],
        ["mcx-tobyflow", "--json", "get-job", "--stdin"],
        ["mcx-tobyflow", "--json", "get-job", "--stdin"],
    ]
    submit = child.call_args_list[2].kwargs
    assert submit["env"]["TOBYFLOW_MCP_AUTH"] == "Bearer example-token"
    params = json.loads(submit["input"])
    assert UUID(params.pop("idempotency_key")).version == 4
    assert params == {
        "prompt": "sun",
        "provider": "flow",
        "model": "Nano Banana 2.5",
        "resolution": "2k",
        "flow_thinking_level": "high",
        "ratio": "4:3",
        "count": 1,
        "runner_id": "panel",
        "download_resolution": "2k",
        "auto_download": False,
        **({"refs": [URL]} if operation == "i2i" else {}),
    }
    assert json.loads(child.call_args.kwargs["input"]) == {"job_id": "abc"}


def test_generate_when_browser_delivery_then_only_matching_tile_saved(child, monkeypatch, tmp_path):
    monkeypatch.setenv("TOBYFLOW_DOWNLOADS", str(tmp_path))
    (tmp_path / "generated.png").write_bytes(PNG)
    child.side_effect = [
        reply(CATALOGUE),
        reply(RUNNERS),
        reply({"job_id": "abc"}),
        reply({"status": "completed"}, f'IMAGE {{"tile_id":"mine","url":"{URL}"}}'),
        reply({"job_id": "list"}),
        reply(
            {
                "status": "completed",
                "results": [
                    {"identity": "other", "status": "failed"},
                    {"source": "history", "identity": "mine", "provider": "flow"},
                ],
            }
        ),
        reply({"job_id": "fetch"}),
        reply({"status": "completed", "downloads": [{"filename": "generated.jpg", "actual_resolution": "4k"}]}),
    ]
    result = TobyFlowBackend().generate(MediaRequest("t2i", "sun", params={"upscale_engine": "tf"}))
    assert result.files[0].read_bytes() == PNG
    assert [call.args[0][2] for call in child.call_args_list[4:]] == [
        "list-saved-results",
        "get-job",
        "get-saved-media",
        "get-job",
    ]
    assert json.loads(child.call_args_list[-2].kwargs["input"]) == {
        "provider": "flow",
        "runner_id": "panel",
        "download_resolution": "4k",
        "delivery": "browser",
        "results": [{"source": "history", "identity": "mine"}],
    }


def test_dry_run_when_local_reference_then_no_discovery(child, png_file, monkeypatch):
    monkeypatch.delenv("TOBYFLOW_MCP_KEY")
    result = TobyFlowBackend().generate(MediaRequest("i2i", "sky", images=(png_file,), dry_run=True))
    assert "refs" in str(result.raw["payload"])
    child.assert_not_called()


@pytest.mark.parametrize(
    "params", [{"count": 5}, {"ratio": "9:16"}, {"model_not_an_option": True}, {"thinking": "wrong"}]
)
def test_generate_when_bad_params_then_no_submission(params, child):
    child.return_value = reply(CATALOGUE)
    with pytest.raises(BackendError):
        TobyFlowBackend().generate(MediaRequest("t2i", "sky", params=params))
    assert all(call.args[0][2] == "list-capabilities" for call in child.call_args_list)


def test_generate_when_runner_ambiguous_then_no_submission(child):
    child.side_effect = [reply(CATALOGUE), reply(RUNNERS * 2)]
    with pytest.raises(BackendError, match="runner"):
        TobyFlowBackend().generate(MediaRequest("t2i", "sky"))
    assert child.call_count == 2


def test_models_skips_other_media_and_rejects_malformed_image(child):
    child.side_effect = [
        reply({"provider_models": [{"media_type": "audio"}, CATALOGUE["provider_models"][0]]}),
        reply({"provider_models": [{"media_type": "image"}]}),
    ]
    assert TobyFlowBackend().models() == [{"id": "Nano Banana 2.5", "provider": "flow"}]
    with pytest.raises(BackendError, match="provider_models"):
        TobyFlowBackend().models()


@pytest.mark.parametrize("extra", [[], [{"status": "failed", "reason": "other transfer refused"}]])
def test_when_saved_browser_name_exists_then_prefer_its_suffix(child, monkeypatch, tmp_path, extra):
    monkeypatch.setenv("TOBYFLOW_DOWNLOADS", str(tmp_path))
    (tmp_path / "generated.png").write_bytes(PNG + b"old")
    (tmp_path / "generated.webp").write_bytes(PNG + b"new")
    child.side_effect = [
        reply({"status": "completed"}, 'IMAGE {"tile_id":"mine"}'),
        reply({"job_id": "list"}),
        reply({"status": "completed", "results": [{"identity": "mine"}]}),
        reply({"job_id": "fetch"}),
        reply(
            {"status": "completed", "downloads": [{"filename": "generated.webp", "actual_resolution": "2k"}]}, *extra
        ),
    ]
    token = "i2i:sample?runner_id=panel&provider=flow&size=2k"
    result = TobyFlowBackend().query(token)
    assert result.files[0].read_bytes() == PNG + b"new"
    if extra:
        assert "other transfer refused" in str(result.raw["failures"])


def test_when_tobyflow_returns_audio_as_reference_then_refuse_before_submission(child, tmp_path):
    source = tmp_path / "reference.ogg"
    source.write_bytes(b"audio")
    with pytest.raises(BackendError, match="Expected an image"):
        TobyFlowBackend().generate(MediaRequest("i2i", "sky", images=(str(source),), dry_run=True))
    child.assert_not_called()


def test_when_tobyflow_status_is_paused_then_recover_job(child):
    child.side_effect = [reply({"status": "running", "execution_control": {"state": "paused"}})]
    with pytest.raises(BackendError, match=r"t2i:abc.*paused"):
        TobyFlowBackend().query("t2i:abc")
    child.assert_called_once()


def test_when_reuse_refs_then_require_homogeneous_reference_type(child):
    tile = "058efe36-068f-4ec1-a065-539f7d8f6df5"
    result = TobyFlowBackend().generate(MediaRequest("i2i", "sky", images=(tile,), dry_run=True))
    assert json.loads(result.raw["payload"][-1])["reuse_refs"] == [{"provider": "flow", "tile_id": tile}]
    with pytest.raises(BackendError, match="mix"):
        TobyFlowBackend().generate(MediaRequest("i2i", "sky", images=(tile, URL), dry_run=True))
    child.assert_not_called()


def test_when_only_one_of_two_returned_then_report_original_id(child, wire):
    wire.handler = lambda request: httpx.Response(200, content=PNG)
    child.side_effect = [
        reply(CATALOGUE),
        reply(RUNNERS),
        reply({"job_id": "abc"}),
        reply({"status": "completed"}, f'IMAGE {{"url":"{URL}"}}'),
    ]
    result = TobyFlowBackend().generate(MediaRequest("t2i", "sun", params={"count": 2}))
    assert "t2i:abc" in result.raw["failures"][0] and "1 of 2" in result.raw["failures"][0]
    assert child.call_count == 4
    assert Path("sun.png").read_bytes() == PNG


@pytest.mark.parametrize("delivery_failed", [True, False])
def test_when_terminal_error_then_only_recover_already_generated_media(child, monkeypatch, tmp_path, delivery_failed):
    monkeypatch.setenv("TOBYFLOW_DOWNLOADS", str(tmp_path))
    (tmp_path / "generated.png").write_bytes(PNG)
    terminal = reply(
        {"status": "failed", "error_message": "provider failure"},
        "GENERATION SUMMARY\n" + json.dumps({"delivery_failed": delivery_failed}),
    )
    terminal.stdout = json.dumps(json.loads(terminal.stdout) | {"isError": True}).encode()
    child.side_effect = [
        reply(CATALOGUE),
        reply(RUNNERS),
        reply({"job_id": "abc"}),
        terminal,
        reply({"job_id": "list"}),
        reply(
            {
                "status": "completed",
                "results": [
                    {"identity": "mine", "created_at": 10**14, "prompt": "sun"},
                    {"identity": "older", "created_at": 1, "prompt": "sun"},
                ],
            }
        ),
        reply({"job_id": "fetch"}),
        reply({"status": "completed", "downloads": [{"filename": "generated.png", "actual_resolution": "4k"}]}),
    ]
    request = MediaRequest("t2i", "sun", params={"upscale_engine": "tf"})
    if delivery_failed:
        assert TobyFlowBackend().generate(request).files[0].read_bytes() == PNG
    else:
        with pytest.raises(BackendError, match=r"t2i:abc.*provider failure"):
            TobyFlowBackend().generate(request)
        assert child.call_count == 4
    assert sum(call.args[0][2] == "gen-image" for call in child.call_args_list) == 1


def test_browser_delivery_timeout_keeps_original_job(child):
    child.side_effect = [
        reply({"status": "completed"}, 'IMAGE {"tile_id":"mine"}'),
        reply({"job_id": "list"}),
        *[subprocess.TimeoutExpired([], 120) for _ in range(5)],
    ]
    token = "i2i:sample?runner_id=panel&provider=flow&size=2k"
    result = TobyFlowBackend().query(token)
    assert result.job_id == token and not result.files
    assert child.call_count == 7


@pytest.mark.parametrize("op", ["t2i", "i2i"])
def test_opencli_uses_exact_arguments_and_resumes_download_only(child, op, png_file):
    child.return_value = subprocess.CompletedProcess([], 0, '[{"id":"tile","project":"book"}]', "")
    refs = (png_file,) if op == "i2i" else ()
    params = {"engine": "oc", "wait": False, "project": "book"}
    backend = TobyFlowBackend()
    backend.generate(MediaRequest(op, "sky", images=refs, params=params, dry_run=True))
    child.assert_not_called()
    job = backend.generate(MediaRequest(op, "sky", images=refs, params=params))
    assert child.call_args.args[0] == [
        "opencli",
        "vexy-flow",
        "image",
        "-f",
        "json",
        "--size",
        "none",
        "--wait",
        "600",
        *(["--image", str(Path(png_file).resolve())] if refs else []),
        "--resolution",
        "2k",
        "--count",
        "1",
        "--project",
        "book",
        "--",
        "sky",
    ]
    assert job.job_id.startswith(op + ":oc:tile?")

    def download(args, **kwargs):
        assert args[:-1] == [
            "opencli",
            "vexy-flow",
            "download",
            "-f",
            "json",
            "tile",
            "--size",
            "4k",
            "--project",
            "book",
            "--out",
        ]
        target = Path(args[-1]) / "tile.png"
        target.write_bytes(PNG)
        return subprocess.CompletedProcess(args, 0, json.dumps([{"path": str(target)}]), "")

    child.side_effect = download
    result = backend.query(job.job_id)
    assert result.files[0].read_bytes() == PNG and child.call_count == 2


def test_opencli_confirmation_requires_boolean(child):
    with pytest.raises(BackendError, match="yes"):
        TobyFlowBackend().generate(MediaRequest("t2i", "sky", params={"engine": "oc", "yes": "false"}))
    child.assert_not_called()


def test_opencli_download_failure_keeps_job(child):
    token = "t2i:oc:tile?project=book&size=4k"
    child.return_value = subprocess.CompletedProcess([], 0, '[{"path":"missing.png"}]', "")
    with pytest.raises(BackendError, match="t2i:oc:tile"):
        TobyFlowBackend().query(token)
    child.assert_called_once()


@pytest.mark.parametrize("key", ["identity", "tile_id"])
def test_tobyflow_uses_flow_for_default_upscale(child, key):
    responses = iter(
        [
            reply(CATALOGUE),
            reply(RUNNERS),
            reply({"job_id": "abc"}),
            reply({"status": "completed"}, 'IMAGE {"tile_id":"mine"}'),
            reply({"job_id": "list"}),
            reply({"status": "completed", "project_id": "art", "results": [{key: "mine"}]}),
        ]
    )

    def respond(args, **kwargs):
        if args[0] == "mcx-tobyflow":
            return next(responses)
        assert args[:-1] == [
            "opencli",
            "vexy-flow",
            "download",
            "-f",
            "json",
            "mine",
            "--size",
            "4k",
            "--project",
            "art",
            "--out",
        ]
        target = Path(args[-1]) / "tile.png"
        target.write_bytes(PNG)
        return subprocess.CompletedProcess(args, 0, json.dumps([{"path": str(target)}]), "")

    child.side_effect = respond
    result = TobyFlowBackend().generate(MediaRequest("t2i", "sun"))
    assert result.files[0].read_bytes() == PNG and child.call_count == 7


def test_opencli_cannot_inject_credit_approval(child):
    request = MediaRequest("t2i", "sky", model="--yes", params={"engine": "oc"})
    with pytest.raises(BackendError, match="model"):
        TobyFlowBackend().generate(request)
    child.assert_not_called()


def test_opencli_partial_result_reports_retrievable_tile(child):
    child.return_value = subprocess.CompletedProcess([], 0, '[{"id":"tile","project":"book"}]', "")
    request = MediaRequest("t2i", "sky", params={"engine": "oc", "count": 4, "yes": True, "wait": False})
    result = TobyFlowBackend().generate(request)
    assert result.job_id.startswith("t2i:oc:tile") and "1 of 4" in str(result.raw["failures"])
    child.assert_called_once()
    assert child.call_args.args[0][-3:] == ["--yes", "--", "sky"]


def test_opencli_when_download_unavailable_then_retries_only_download(child):
    child.side_effect = subprocess.TimeoutExpired([], 1)
    token = "t2i:oc:tile?project=book&size=4k"
    assert TobyFlowBackend().query(token).job_id == token
    assert child.call_count == 5 and all("download" in call.args[0] for call in child.call_args_list)


@pytest.mark.parametrize("match", ["job", "item", "prompt"])
def test_query_when_saved_result_then_prefer_ids_before_provider_shortening(child, monkeypatch, tmp_path, match):
    monkeypatch.setattr("twat_genai.backends.tobyflow.time.time", lambda: 10)
    monkeypatch.setenv("TOBYFLOW_DOWNLOADS", str(tmp_path))
    (tmp_path / "generated.png").write_bytes(PNG)
    prompt = "a detailed prompt " * 30
    shortened = prompt[:200] + "…"
    row = {
        "job": {"job_id": "abc"},
        "item": {"id": "i1"},
        "prompt": {"created_at": 10000, "prompt": shortened},
    }[match]
    others = [
        {"identity": "old", "created_at": 9999, "prompt": shortened},
        {"identity": "short", "created_at": 10000, "prompt": prompt[:20] + "…"},
        {"identity": "foreign", "created_at": 10000, "prompt": prompt, "job_id": "someone_else"},
    ]
    if match != "prompt":
        others.append({"identity": "another", "created_at": 10000, "prompt": prompt})
    child.side_effect = [
        reply(CATALOGUE),
        reply(RUNNERS),
        reply({"job_id": "abc"}),
        reply({"status": "completed"}, 'IMAGE {"item_id":"i1","tile_id":"missing"}'),
        reply({"job_id": "list"}),
        reply({"status": "completed", "results": [*others, {"identity": "mine", **row}]}),
        reply({"job_id": "fetch"}),
        reply({"status": "completed", "downloads": [{"filename": "generated.png", "actual_resolution": "2k"}]}),
    ]
    request = MediaRequest("t2i", prompt, params={"wait": False, "download_resolution": "2k"})
    token = TobyFlowBackend().generate(request).job_id
    assert "detailed" not in token
    assert TobyFlowBackend().query(token).files[0].read_bytes() == PNG
    assert json.loads(child.call_args_list[-2].kwargs["input"])["results"][0]["identity"] == "mine"


@pytest.mark.parametrize("engine", ["oc", "tf"])
def test_query_when_profile_set_then_same_profile_used_for_delivery(child, engine):
    profile = "Studio & East"
    request = MediaRequest("t2i", "sun", params={"engine": engine, "profile": profile, "wait": False})
    if engine == "oc":
        child.return_value = subprocess.CompletedProcess([], 0, '[{"id":"tile","project":"book"}]', "")
    else:
        child.side_effect = [reply(CATALOGUE), reply(RUNNERS), reply({"job_id": "abc"})]
    token = TobyFlowBackend().generate(request).job_id
    if engine == "oc":
        assert child.call_args.args[0][:5] == ["opencli", "--profile", profile, "vexy-flow", "image"]
    else:
        assert "profile" not in json.loads(child.call_args.kwargs["input"])

    responses = iter(
        [
            reply({"status": "completed"}, 'IMAGE {"tile_id":"mine"}'),
            reply({"job_id": "list"}),
            reply({"status": "completed", "project_id": "art", "results": [{"identity": "mine"}]}),
        ]
    )

    def respond(args, **kwargs):
        if args[0] == "mcx-tobyflow":
            return next(responses)
        assert args[:5] == ["opencli", "--profile", profile, "vexy-flow", "download"]
        target = Path(args[-1]) / "tile.png"
        target.write_bytes(PNG)
        return subprocess.CompletedProcess(args, 0, json.dumps([{"path": str(target)}]), "")

    child.side_effect = respond
    assert TobyFlowBackend().query(token).files[0].read_bytes() == PNG


@pytest.mark.parametrize("error_field", ["error_message", "error"])
def test_query_when_browser_batch_fails_then_save_available_item_before_error(
    child, monkeypatch, tmp_path, error_field
):
    monkeypatch.setenv("TOBYFLOW_DOWNLOADS", str(tmp_path))
    (tmp_path / "generated.png").write_bytes(PNG)
    child.side_effect = [
        reply(
            {"status": "failed", error_field: "second item rejected", "generated_result_count": 1},
            'IMAGE {"tile_id":"mine"}',
        ),
        reply({"job_id": "list"}),
        reply({"status": "completed", "results": [{"identity": "mine"}]}),
        reply({"job_id": "fetch"}),
        reply({"status": "completed", "downloads": [{"filename": "generated.png", "actual_resolution": "2k"}]}),
    ]
    token = "t2i:sample?runner_id=panel&provider=flow&size=2k&count=2"
    result = TobyFlowBackend().query(token, output=Path("first.png"))
    failures = str(result.raw["failures"])
    assert token in failures and "second item rejected" in failures and "1 of 2" in failures
    assert result.files == (Path("first.png"),) and Path("first.png").read_bytes() == PNG


@pytest.mark.parametrize("wait", [False, True])
def test_opencli_when_partial_batch_then_save_before_reporting_on_collect(child, wait):
    def respond(args, **kwargs):
        if args[2] == "image":
            return subprocess.CompletedProcess([], 0, '[{"id":"tile","project":"book"}]', "")
        target = Path(args[-1]) / "tile.png"
        target.write_bytes(PNG)
        return subprocess.CompletedProcess(args, 0, json.dumps([{"path": str(target)}]), "")

    child.side_effect = respond
    request = MediaRequest("t2i", "sky", params={"engine": "oc", "count": 2, "wait": wait}, output=Path("first.png"))
    result = TobyFlowBackend().generate(request)
    if not wait:
        assert result.job_id and "1 of 2" in str(result.raw["failures"])
        result = TobyFlowBackend().query(result.job_id, output=Path("first.png"))
    assert "1 of 2" in str(result.raw["failures"])
    assert result.files == (Path("first.png"),) and Path("first.png").read_bytes() == PNG
    assert child.call_count == 2


def test_query_when_first_download_fails_then_still_save_other_item(child, monkeypatch, tmp_path):
    monkeypatch.setenv("TOBYFLOW_DOWNLOADS", str(tmp_path))
    (tmp_path / "generated.png").write_bytes(PNG)
    child.side_effect = [
        reply({"status": "completed"}, 'IMAGE {"tile_id":"a"}', 'IMAGE {"tile_id":"b"}'),
        reply({"job_id": "list"}),
        reply({"status": "completed", "results": [{"identity": "a"}, {"identity": "b"}]}),
        reply({"job_id": "fetch"}),
        reply({"status": "failed", "error_message": "expired"}),
        reply({"job_id": "fetch2"}),
        reply({"status": "completed", "downloads": [{"filename": "generated.png", "actual_resolution": "2k"}]}),
    ]
    token = "t2i:sample?runner_id=panel&provider=flow&size=2k&count=2"
    result = TobyFlowBackend().query(token, output=Path("second.png"))
    assert "expired" in str(result.raw["failures"])
    assert result.files == (Path("second.png"),) and Path("second.png").read_bytes() == PNG


@pytest.mark.parametrize("engine", ["tf", "oc"])
def test_generate_when_raising_timeout_then_applied_to_submission_only(child, engine):
    if engine == "tf":
        child.side_effect = [reply(CATALOGUE), reply(RUNNERS), reply({"job_id": "abc"})]
    else:
        child.return_value = subprocess.CompletedProcess([], 0, '[{"id":"tile","project":"book"}]', "")
    request = MediaRequest("t2i", "sun", params={"engine": engine, "submit_timeout": 2200, "wait": False})
    TobyFlowBackend().generate(request)
    assert child.call_args.kwargs["timeout"] == 2200
    assert "submit_timeout" not in str(child.call_args)


def test_query_when_browser_wait_ends_then_report_last_status(child, monkeypatch, warnings):
    from twat_genai.backends import _http

    clock = Mock()
    clock.monotonic.side_effect = [0, 0, 121]
    monkeypatch.setattr(_http, "time", clock)
    child.side_effect = [
        reply({"status": "completed"}, 'IMAGE {"tile_id":"mine"}'),
        reply({"job_id": "listing"}),
        reply({"status": "PREPARING"}),
    ]
    token = "t2i:sample?runner_id=panel&provider=flow&size=2k"
    assert TobyFlowBackend().query(token).job_id == token
    assert "PREPARING" in "".join(warnings)


def test_query_when_unreadable_browser_poll_then_retry_status_only(child, monkeypatch):
    from twat_genai.backends import _http

    delays = []
    monkeypatch.setattr(_http, "sleep", delays.append)
    child.side_effect = [
        reply({"status": "completed"}, 'IMAGE {"tile_id":"mine"}'),
        reply({"job_id": "listing"}),
        *[reply({"url": URL}) for _ in range(_http.JOB_ATTEMPTS)],
    ]
    token = "t2i:sample?runner_id=panel&provider=flow&size=2k"
    assert TobyFlowBackend().query(token).job_id == token
    assert [c.args[0][2] for c in child.call_args_list].count("list-saved-results") == 1
    assert delays == [2, 4, 8, 10]


def test_query_when_failed_without_saved_selectors_then_ignore_url(child, wire):
    child.return_value = reply({"status": "failed", "error_message": "rejected", "result_count": 1, "url": URL})
    with pytest.raises(BackendError, match="rejected"):
        TobyFlowBackend().query("t2i:sample")
    assert not wire.requests


def test_generate_when_unrelated_runner_failed_then_use_online_one(child):
    dead = {"runner_id": "old", "online": False, "label": "Laptop", "status": "error", "error": "lost"}
    child.side_effect = [reply(CATALOGUE), reply([dead, *RUNNERS]), reply({"job_id": "abc"})]
    result = TobyFlowBackend().generate(MediaRequest("t2i", "sun", params={"wait": False}))
    assert result.job_id
    assert json.loads(child.call_args.kwargs["input"])["runner_id"] == "panel"


def test_opencli_keeps_valid_tile_alongside_malformed_item(child):
    child.return_value = reply([None, {"id": "tile", "project": "book"}])
    request = MediaRequest("t2i", "sky", params={"engine": "oc", "count": 2, "wait": False})
    result = TobyFlowBackend().generate(request)
    assert result.job_id.startswith("t2i:oc:tile") and "1 of 2" in str(result.raw["failures"])
    child.assert_called_once()


@pytest.mark.parametrize("target", ["resolution", "option"])
def test_failed_selected_resolution_blocks_generation(child, target):
    from copy import deepcopy

    catalogue = deepcopy(CATALOGUE)
    resolution = catalogue["provider_models"][0]["config"]["generation_resolutions"]
    (resolution if target == "resolution" else resolution["options"][0])["success"] = False
    child.side_effect = [reply(catalogue), reply(RUNNERS), reply({"job_id": "paid"})]
    with pytest.raises(BackendError, match="success"):
        TobyFlowBackend().generate(MediaRequest("t2i", "sky", params={"wait": False}))
    child.assert_called_once()


def test_refused_saved_result_never_delivered(child):
    child.side_effect = [
        reply({"status": "completed"}, 'IMAGE {"tile_id":"mine"}'),
        reply({"job_id": "list"}),
        reply({"status": "completed", "results": [{"identity": "mine", "status": "failed", "reason": "policy"}]}),
    ]
    with pytest.raises(BackendError, match="policy"):
        TobyFlowBackend().query("t2i:sample?runner_id=panel&provider=flow&size=2k")
    assert child.call_count == 3
