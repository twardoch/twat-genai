# this_file: tests/test_modelslab.py
"""ModelsLab payloads, queued jobs and provider failures."""

from __future__ import annotations

import json
from unittest.mock import Mock

import httpx
import pytest

from tests.conftest import PNG, Wire
from twat_genai import BackendError
from twat_genai.backends import _http
from twat_genai.backends.base import MediaRequest
from twat_genai.backends.modelslab import ModelsLabBackend

CDN = "https://cdn.example"


def body(request: httpx.Request) -> dict:
    return json.loads(request.content)


def test_t2i_when_success_then_default_payload_and_proxy_image_saved(wire, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        return httpx.Response(200, json={"status": "success", "proxy_links": [f"{CDN}/image.png"]})

    wire.handler = answer
    result = ModelsLabBackend().generate(MediaRequest("t2i", "a cat"))

    assert body(wire.sent("POST")[0]) == {
        "key": "ml-key",
        "model_id": "nanobanana-lite-pretrained",
        "prompt": "a cat",
        "width": 512,
        "height": 512,
        "samples": 1,
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
        "safety_checker": "no",
        "negative_prompt": "ugly, blurry, low quality",
    }
    assert result.files == (tmp_path / "a-cat.png",)
    assert result.urls == (f"{CDN}/image.png",)


def test_i2i_when_remote_image_then_payload_uses_it_without_upload(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    wire.handler = lambda request: (
        httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        if request.method == "GET"
        else httpx.Response(200, json={"status": "success", "output": f"{CDN}/edited.png"})
    )

    request = MediaRequest(
        "i2i",
        "make it blue",
        images=("https://input.example/a.png",),
        model="hidream-o1",
        params={"size": "1024x768", "strength": 0.4, "seed": 7},
    )
    ModelsLabBackend().generate(request)

    sent = wire.sent("POST")
    assert len(sent) == 1
    assert sent[0].url.path.endswith("/images/img2img")
    assert body(sent[0]) == {
        "key": "ml-key",
        "model_id": "hidream-o1",
        "prompt": "make it blue",
        "width": 1024,
        "height": 768,
        "samples": 1,
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
        "safety_checker": "no",
        "negative_prompt": "ugly, blurry, low quality",
        "init_image": "https://input.example/a.png",
        "strength": 0.4,
        "seed": 7,
    }


def test_i2i_when_local_image_then_uploads_once_before_generation(wire, monkeypatch, png_file):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/base64_to_url"):
            return httpx.Response(200, json={"status": "success", "output": [f"{CDN}/input.png"]})
        if request.method == "GET":
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        return httpx.Response(200, json={"status": "success", "output": [f"{CDN}/edited.png"]})

    wire.handler = answer
    ModelsLabBackend().generate(MediaRequest("i2i", "edit", images=(png_file,)))

    upload, generation = wire.sent("POST")
    assert body(upload)["base64_string"].startswith("data:image/png;base64,")
    assert body(generation)["init_image"] == f"{CDN}/input.png"


def test_generate_when_key_missing_then_no_request(wire, monkeypatch):
    monkeypatch.delenv("MODELSLAB_API_KEY", raising=False)
    with pytest.raises(BackendError, match="MODELSLAB_API_KEY"):
        ModelsLabBackend().generate(MediaRequest("t2i", "a cat"))
    assert not wire.requests


def test_models_when_no_key_then_fallback_catalog_needs_no_request(wire, monkeypatch):
    monkeypatch.delenv("MODELSLAB_API_KEY", raising=False)
    assert [item["id"] for item in ModelsLabBackend().models()] == [
        "nanobanana-lite-pretrained",
        "hidream-o1",
    ]
    assert not wire.requests


def test_models_when_key_set_then_merges_public_image_models(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "private-modelslab-key")
    wire.handler = lambda request: httpx.Response(
        200,
        json=[
            {
                "model_id": "public-flux",
                "model_category": "flux",
                "description": "echo private-modelslab-key",
            },
            {"model_id": "ignored", "model_category": "audio"},
        ],
    )

    models = ModelsLabBackend().models()

    assert [item["id"] for item in models] == ["nanobanana-lite-pretrained", "hidream-o1", "public-flux"]
    assert models[-1]["description"] == "echo ***"
    assert body(wire.sent("POST")[0]) == {"key": "private-modelslab-key"}


def test_generate_when_http_error_then_submission_is_not_retried_and_key_is_redacted(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "private-modelslab-key")
    wire.handler = lambda request: httpx.Response(500, text="private-modelslab-key failed")

    with pytest.raises(BackendError, match="may have been accepted") as caught:
        ModelsLabBackend().generate(MediaRequest("t2i", "a cat"))

    assert "private-modelslab-key" not in str(caught.value)
    assert len(wire.sent("POST")) == 1


def test_dry_run_when_no_key_then_payload_is_returned_without_request(wire):
    request = MediaRequest(
        "i2i",
        "edit",
        images=("https://input.example/a.png",),
        dry_run=True,
    )
    result = ModelsLabBackend().generate(request)

    assert result.raw["payload"]["key"] == "<MODELSLAB_API_KEY>"
    assert result.raw["payload"]["init_image"] == "https://input.example/a.png"
    assert not wire.requests


def test_dry_run_when_local_image_is_missing_then_fails_without_request(wire, tmp_path):
    request = MediaRequest("i2i", "edit", images=(str(tmp_path / "missing.png"),), dry_run=True)
    with pytest.raises(BackendError, match="Cannot read input"):
        ModelsLabBackend().generate(request)
    assert not wire.requests


def test_generate_when_polling_times_out_then_job_id_returned_without_resubmission(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    answers = iter(
        [
            {"status": "processing", "id": 42},
            {"status": "processing", "eta": 10},
        ]
    )
    wire.handler = lambda request: httpx.Response(200, json=next(answers))

    result = ModelsLabBackend().generate(MediaRequest("t2i", "a cat", params={"timeout": 0}))

    assert (result.files, result.job_id) == ((), "t2i:42")
    assert [request.url.path for request in wire.sent("POST")] == [
        "/api/v6/images/text2img",
        "/api/v6/images/fetch",
    ]


def test_generate_when_job_id_echoes_key_then_returned_id_is_redacted(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "private-modelslab-key")
    answers = iter(
        [
            {"status": "processing", "id": "private-modelslab-key-42"},
            {"status": "processing"},
        ]
    )
    wire.handler = lambda request: httpx.Response(200, json=next(answers))

    result = ModelsLabBackend().generate(MediaRequest("t2i", "a cat", params={"timeout": 0}))

    assert result.job_id == "t2i:***-42"
    assert body(wire.sent("POST")[1])["request_id"] == "private-modelslab-key-42"


def test_generate_when_output_url_echoes_key_then_no_download(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "private-modelslab-key")

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        return httpx.Response(
            200,
            json={"status": "success", "output": f"{CDN}/private-modelslab-key/image.png"},
        )

    wire.handler = answer
    with pytest.raises(BackendError, match="credential") as error:
        ModelsLabBackend().generate(MediaRequest("t2i", "a cat"))
    assert not wire.sent("GET")
    assert "private-modelslab-key" not in str(error.value)


def test_generate_when_poll_reports_failure_then_error_preserves_job_id(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    answers = iter(
        [
            {"status": "processing", "id": 42},
            {"status": "failed", "message": "worker stopped"},
        ]
    )
    wire.handler = lambda request: httpx.Response(200, json=next(answers))

    with pytest.raises(BackendError, match=r"(?s)worker stopped.*Job: t2i:42"):
        ModelsLabBackend().generate(MediaRequest("t2i", "a cat"))

    assert len(wire.sent("POST")) == 2


def test_generate_when_poll_has_eta_then_sleep_is_clamped(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    sleeps = []
    monkeypatch.setattr(_http, "sleep", sleeps.append)
    answers = iter(
        [
            {"status": "processing", "id": 42},
            {"status": "processing", "eta": 99},
            {"status": "success", "output": f"{CDN}/image.png"},
        ]
    )

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        return httpx.Response(200, json=next(answers))

    wire.handler = answer
    ModelsLabBackend().generate(MediaRequest("t2i", "a cat"))

    assert sleeps == [15.0]


def test_query_when_complete_then_checks_once_and_saves_dict_output(wire, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        return httpx.Response(
            200,
            json={"status": "success", "output": {"1": f"{CDN}/b.png", "0": f"{CDN}/a.png"}},
        )

    wire.handler = answer
    result = ModelsLabBackend().query("i2i:42")

    assert result.files == (tmp_path / "modelslab-42-1.png", tmp_path / "modelslab-42-2.png")
    assert result.urls == (f"{CDN}/a.png", f"{CDN}/b.png")
    assert len(wire.sent("POST")) == 1


def test_query_when_still_processing_then_returns_job_id_without_files(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    wire.handler = lambda request: httpx.Response(200, json={"status": "processing"})

    result = ModelsLabBackend().query("t2i:42")

    assert (result.files, result.job_id) == ((), "t2i:42")
    assert len(wire.sent("POST")) == 1


@pytest.mark.parametrize("job_id", ["42", "video:42", "t2i:"])
def test_query_when_job_id_invalid_then_no_request(job_id, wire):
    with pytest.raises(BackendError, match="ModelsLab job ID"):
        ModelsLabBackend().query(job_id)
    assert not wire.requests


def test_generate_when_unknown_model_then_no_paid_request(wire, monkeypatch, png_file):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    wire.handler = lambda request: httpx.Response(200, json=[])
    with pytest.raises(BackendError, match="Unsupported model"):
        ModelsLabBackend().generate(MediaRequest("i2i", "test", images=(png_file,), model="typo"))
    assert [r.url.path for r in wire.requests] == ["/api/v4/dreambooth/model_list"]


def test_generate_when_upload_not_a_url_then_no_paid_request(wire, monkeypatch, png_file):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    wire.handler = lambda request: httpx.Response(200, json={"status": "success", "output": "bad"})
    with pytest.raises(BackendError, match="uploaded-image URL"):
        ModelsLabBackend().generate(MediaRequest("i2i", "test", images=(png_file,)))
    assert [r.url.path for r in wire.requests] == ["/api/v6/base64_to_url"]


def test_generate_when_immediate_success_interrupted_then_report_job_and_url(wire, monkeypatch, warnings):
    monkeypatch.setenv("MODELSLAB_API_KEY", "test-secret")
    url = f"{CDN}/paid.png"

    def respond(req):
        if req.method == "GET":
            raise KeyboardInterrupt
        return httpx.Response(200, json={"status": "success", "id": 123, "output": [url]})

    wire.handler = respond
    with pytest.raises(KeyboardInterrupt):
        ModelsLabBackend().generate(MediaRequest("t2i", "a cat"))
    message = "".join(warnings)
    assert "t2i:123" in message and url in message


def test_generate_when_cdn_is_late_then_retries_and_drops_headers_on_redirect(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    replies = iter(
        [
            httpx.Response(200, json={"status": "success", "output": f"{CDN}/a.png"}),
            httpx.Response(404),
            httpx.Response(403),
            httpx.Response(302, headers={"location": "https://other.example/a.png"}),
            httpx.Response(200, content=PNG),
        ]
    )
    wire.handler = lambda req: next(replies)
    result = ModelsLabBackend().generate(MediaRequest("t2i", "cat"))
    assert result.files[0].read_bytes() == PNG
    assert len(wire.sent("POST")) == 1
    agents = [req.headers["user-agent"] for req in wire.sent("GET")]
    assert all("Chrome/120.0.0.0" in ua for ua in agents[:3])
    assert "Chrome" not in agents[3]


@pytest.mark.parametrize("status", ["queued", "pending", "processing"])
def test_generate_when_accepted_then_retries_only_fetch(wire, monkeypatch, status):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    replies = iter(
        [
            httpx.Response(200, json={"status": status, "id": 99, "message": "started"}),
            httpx.Response(404),
            httpx.Response(200, json={"status": "processing"}),
        ]
    )
    wire.handler = lambda req: next(replies)
    result = ModelsLabBackend().generate(MediaRequest("t2i", "cat", params={"timeout": 0}))
    assert result.job_id == "t2i:99" and result.raw["message"] == "started"
    assert [r.url.path.split("/")[-1] for r in wire.requests] == ["text2img", "fetch", "fetch"]


@pytest.mark.parametrize("answer", [{"status": "processing"}, {"status": "unusual", "id": 99}])
def test_generate_when_submission_unclear_then_preserves_evidence(wire, monkeypatch, answer):
    monkeypatch.setenv("MODELSLAB_API_KEY", "private-modelslab-key")
    wire.handler = lambda req: httpx.Response(200, json={**answer, "message": "started private-modelslab-key"})
    with pytest.raises(BackendError) as caught:
        ModelsLabBackend().generate(MediaRequest("t2i", "cat"))
    message = str(caught.value)
    assert _http.MAYBE_ACCEPTED in message and "started ***" in message
    assert all(str(value) in message for value in answer.values())
    assert len(wire.requests) == 1


def test_models_when_error_in_success_response_then_shows_message(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    wire.handler = lambda req: httpx.Response(200, json={"status": "error", "message": "limit reached"})
    with pytest.raises(BackendError, match="limit reached"):
        ModelsLabBackend().models()


def test_generate_when_failed_with_id_then_reports_job_and_provider(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    wire.handler = lambda req: httpx.Response(200, json={"status": "failed", "id": 43, "message": "worker lost"})
    with pytest.raises(BackendError) as caught:
        ModelsLabBackend().generate(MediaRequest("t2i", "cat"))
    assert all(part in str(caught.value) for part in ("43", "failed", "worker lost"))


def test_generate_when_finished_but_download_fails_then_includes_provider(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    answer = {"status": "success", "id": 43, "message": "stored", "output": f"{CDN}/a.png"}
    wire.handler = lambda req: httpx.Response(200, json=answer) if req.method == "POST" else httpx.Response(404)
    with pytest.raises(BackendError) as caught:
        ModelsLabBackend().generate(MediaRequest("t2i", "cat"))
    assert all(part in str(caught.value) for part in ("t2i:43", "success", "stored", "a.png"))


def test_query_when_queued_then_preserves_provider_status_and_message(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    wire.handler = lambda req: httpx.Response(200, json={"status": "queued", "message": "waiting for worker"})
    result = ModelsLabBackend().query("t2i:42")
    assert result.job_id == "t2i:42" and result.raw == {"status": "queued", "message": "waiting for worker"}


def test_generate_when_status_updates_then_keeps_latest_message_and_id(wire, monkeypatch):
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    replies = iter([{"id": 42, "status": "queued"}, {"status": "pending", "message": "new reason", "eta": 42}])
    wire.handler = lambda req: httpx.Response(200, json=next(replies))
    result = ModelsLabBackend().generate(MediaRequest("t2i", "cat", params={"timeout": 0}))
    assert result.raw == {"id": 42, "status": "pending", "message": "new reason", "eta": 42}


def test_generate_when_eta_overflows_then_uses_default_delay_and_keeps_job(
    wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    sleeps: list[float] = []
    monkeypatch.setattr(_http, "sleep", sleeps.append)
    monkeypatch.setattr(_http.time, "monotonic", lambda: sum(sleeps))
    accepted = {"status": "processing", "id": 123, "eta": 10**400}
    wire.handler = lambda req: httpx.Response(
        200, json=accepted if len(wire.requests) == 1 else {"status": "processing"}
    )

    result = ModelsLabBackend().generate(MediaRequest("t2i", "cat", params={"timeout": 6}))

    assert sleeps == [5.0, 1.0]
    assert result.job_id == "t2i:123" and result.raw == accepted


def test_generate_when_fetch_succeeds_but_save_fails_then_keeps_acceptance_message(
    wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    replies = iter(
        [
            {"status": "processing", "id": 123, "message": "accepted task 123", "proxy_links": [f"{CDN}/preview.png"]},
            {"status": "success", "output": [f"{CDN}/a.png"]},
        ]
    )
    wire.handler = lambda req: httpx.Response(200, json=next(replies))
    monkeypatch.setattr("tempfile.mkstemp", Mock(side_effect=OSError("disk full")))

    with pytest.raises(BackendError) as caught:
        ModelsLabBackend().generate(MediaRequest("t2i", "cat"))

    for part in ("t2i:123", "success", "accepted task 123", "a.png", "disk full"):
        assert part in str(caught.value)


def test_generate_when_fetch_updates_message_then_keep_new_message_and_earlier_eta(
    wire: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODELSLAB_API_KEY", "ml-key")
    replies = iter(
        [
            httpx.Response(200, json={"status": "processing", "id": 123, "message": "accepted", "eta": 7}),
            httpx.Response(200, json={"status": "success", "message": "finished", "output": [f"{CDN}/a.png"]}),
            httpx.Response(200, content=PNG),
        ]
    )
    wire.handler = lambda req: next(replies)
    result = ModelsLabBackend().generate(MediaRequest("t2i", "cat"))
    assert result.raw["message"] == "finished" and result.raw["eta"] == 7
