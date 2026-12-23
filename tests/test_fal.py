# this_file: tests/test_fal.py
"""The fal backend against its queue protocol, with a stand-in for the upload SDK."""

from __future__ import annotations

import json
import sys
from io import BytesIO
from types import ModuleType, SimpleNamespace

import httpx
import pytest
from PIL import Image

from tests.conftest import PNG, real_png
from twat_genai import BackendError, generate, query
from twat_genai.backends import _http, _io
from twat_genai.backends.fal import canvas, jobs, loras

CDN = "https://cdn.test"


class Queue:
    """Imitates queue.fal.run: each job answers ``states[job]``, then its result."""

    def __init__(self) -> None:
        self.payloads: list[tuple[str, dict]] = []
        self.states: dict[int, dict] = {}
        self.refuse_after = 99
        self.downloads = httpx.Response

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.test":
            assert "authorization" not in request.headers, "the key must not go to the CDN"
            return httpx.Response(200, content=PNG)
        assert request.headers["authorization"] == "Key fal-test-key"
        path = request.url.path.strip("/")
        if request.method == "POST":
            if len(self.payloads) >= self.refuse_after:
                return httpx.Response(402, text="no balance")
            self.payloads.append((path, json.loads(request.content)))
            return httpx.Response(200, json={"request_id": f"r{len(self.payloads)}"})
        app, _, rest = path.partition("/requests/")
        assert app.count("/") == 1, "job URLs drop the endpoint's sub-path"
        number = int(rest.removesuffix("/status")[1:])
        if rest.endswith("/status"):
            return httpx.Response(200, json=self.states.get(number, {"status": "COMPLETED"}))
        return httpx.Response(200, json={"images": [{"url": f"{CDN}/{number}.png", "content_type": "image/png"}]})


@pytest.fixture
def queue(wire, monkeypatch) -> Queue:
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    wire.handler = Queue()
    return wire.handler


@pytest.fixture
def uploads(monkeypatch) -> list[tuple[bytes, str]]:
    """Replace the SDK and record what would be uploaded."""
    sent: list[tuple[bytes, str]] = []

    def upload(data, mime):
        sent.append((data, mime))
        return f"{CDN}/upload-{len(sent)}"

    module = ModuleType("fal_client")
    module.SyncClient = lambda key: SimpleNamespace(upload=upload)
    monkeypatch.setitem(sys.modules, "fal_client", module)
    return sent


@pytest.fixture(autouse=True)
def bundled_library(monkeypatch):
    """Ignore a twat_os installation and any personal library in it."""
    monkeypatch.setitem(sys.modules, "twat_os.paths", None)


# --- generate ---


def test_t2i_when_done_then_saved(queue, tmp_path):
    result = generate("t2i", "a cat", backend="fal", size="1024x768", num_images=1)
    assert queue.payloads == [
        ("fal-ai/flux-lora", {"prompt": "a cat", "image_size": {"width": 1024, "height": 768}, "num_images": 1})
    ]
    assert result.files == (tmp_path / "a-cat.png",)
    assert (result.urls, result.job_id) == ((f"{CDN}/1.png",), None)
    assert result.raw["images"][0]["url"] == f"{CDN}/1.png"


def test_t2i_when_done_then_raw_names_the_job(queue):
    result = generate("t2i", "a cat", backend="fal", seed=5)
    assert result.raw["job_ids"] == ["t2i:fal-ai/flux-lora/r1"]
    assert (result.raw["endpoint"], result.raw["payload"]) == queue.payloads[0]


def test_t2i_when_payload_has_numeric_keys_then_id_survives(queue):
    result = generate("t2i", "cat", backend="fal", weights={0: 0.1}, wait=False)
    assert result.job_id == "t2i:fal-ai/flux-lora/r1"
    assert result.raw["payload"]["weights"] == {0: 0.1}


def test_t2i_when_preset_size_then_passed_through(queue):
    generate("t2i", "a", backend="fal", size="square_hd")
    assert queue.payloads[0][1]["image_size"] == "square_hd"


def test_t2i_when_braces_without_expand_then_one_job(queue):
    generate("t2i", "a {red,blue} car; fast", backend="fal")
    assert [payload["prompt"] for _, payload in queue.payloads] == ["a {red,blue} car; fast"]


def test_t2i_when_expand_then_one_job_and_file_per_prompt(queue):
    result = generate("t2i", "a {red,blue} car", backend="fal", expand=True)
    assert [payload["prompt"] for _, payload in queue.payloads] == ["a red car", "a blue car"]
    assert [path.name for path in result.files] == ["a-red-blue-car-1.png", "a-red-blue-car-2.png"]
    with pytest.raises(BackendError, match="Unmatched brace"):
        generate("t2i", "a {red", backend="fal", expand=True)


def test_t2i_when_not_waiting_then_job_id_can_be_queried(queue, tmp_path):
    result = generate("t2i", "{a,b}", backend="fal", expand=True, wait=False)
    assert result.job_id == "t2i:fal-ai/flux-lora/r1,t2i:fal-ai/flux-lora/r2"
    queue.states[2] = {"status": "IN_PROGRESS"}
    partial = query("fal", result.job_id)
    assert (partial.operation, partial.urls, partial.job_id) == ("t2i", (f"{CDN}/1.png",), "t2i:fal-ai/flux-lora/r2")
    assert partial.files == (tmp_path / "fal-r1.png",)
    assert partial.files[0].read_bytes() == PNG


def test_query_when_full_endpoint_then_operation_survives(queue):
    result = generate("t2i", "a", backend="fal", model="fal-ai/flux-pro/v1.1", wait=False)
    assert query("fal", result.job_id).operation == "t2i"


def test_query_when_result_is_a_data_uri_then_saved(queue, wire, tmp_path):
    uri = _io.make_data_uri(PNG, "image/png")
    wire.handler = lambda req: (
        queue(req) if req.url.path.endswith("/status") else httpx.Response(200, json={"image": uri})
    )
    result = query("fal", "fal-ai/flux-lora/r1", output=tmp_path / "custom")
    assert result.files == (tmp_path / "custom" / "fal-r1.png",)
    assert result.files[0].read_bytes() == PNG
    assert result.urls == () and not wire.sent("POST")


def test_query_when_one_answer_is_unrecognised_then_report_it_and_save_others(queue, wire, tmp_path):
    wire.handler = lambda req: (
        httpx.Response(200, json={"result": {"media": "https://cdn/lost.png"}})
        if req.url.path.endswith("/requests/r1")
        else queue(req)
    )
    with pytest.raises(BackendError, match=r"r1.*https://cdn/lost\.png") as caught:
        query("fal", "t2i:fal-ai/flux-lora/r1,t2i:fal-ai/flux-lora/r2")
    assert "Saved" in str(caught.value)
    assert [file.read_bytes() for file in tmp_path.iterdir()] == [PNG]


def test_query_when_only_result_is_unreadable_then_id_is_reported_once(queue, wire):
    wire.handler = lambda req: queue(req) if req.url.path.endswith("/status") else httpx.Response(200, json={})
    with pytest.raises(BackendError, match="no media") as caught:
        query("fal", "t2i:fal-ai/flux-lora/r1")
    assert str(caught.value).count("t2i:fal-ai/flux-lora/r1") == 1


def test_query_when_still_running_then_no_files(queue, wire, tmp_path):
    queue.states[1] = {"status": "IN_QUEUE"}
    result = query("fal", "fal-ai/flux-lora/r1")
    assert result.job_id == "t2i:fal-ai/flux-lora/r1"
    assert result.files == () and not list(tmp_path.iterdir())
    assert len(wire.requests) == 1


def test_query_when_output_exists_then_refused(queue, wire, tmp_path):
    path = tmp_path / "keep.png"
    path.write_bytes(b"keep")
    with pytest.raises(BackendError, match="Output exists"):
        query("fal", "fal-ai/flux-lora/r1", output=path)
    assert not wire.requests and path.read_bytes() == b"keep"
    assert query("fal", "fal-ai/flux-lora/r1", output=path, overwrite=True).files == (path,)
    assert path.read_bytes() == PNG and not wire.sent("POST")


def test_t2i_when_time_runs_out_then_job_id_is_returned(queue):
    queue.states[1] = {"status": "IN_QUEUE"}
    result = generate("t2i", "a", backend="fal", timeout=0)
    assert (result.files, result.job_id) == ((), "t2i:fal-ai/flux-lora/r1")


def test_t2i_when_polling_is_down_then_job_id_is_returned(queue, wire, warnings):
    wire.handler = lambda req: queue(req) if req.method == "POST" else httpx.Response(503, text="maintenance")
    result = generate("t2i", "a", backend="fal")
    assert (result.files, result.job_id) == ((), "t2i:fal-ai/flux-lora/r1")
    assert len(wire.sent("GET")) == 5 and len(wire.sent("POST")) == 1
    assert "503" in "".join(warnings)


def test_query_when_provider_is_down_then_backend_error(queue, wire):
    wire.handler = lambda req: httpx.Response(503, text="maintenance")
    with pytest.raises(BackendError, match="503"):
        query("fal", "fal-ai/flux-lora/r1")
    assert len(wire.sent("GET")) == 5 and not wire.sent("POST")


def test_t2i_when_interrupted_then_job_ids_are_logged(queue, warnings, monkeypatch):
    def interrupt(seconds):
        raise KeyboardInterrupt

    queue.states[1] = {"status": "IN_QUEUE"}
    monkeypatch.setattr(_http, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        generate("t2i", "{a,b}", backend="fal", expand=True)
    assert "t2i:fal-ai/flux-lora/r1,t2i:fal-ai/flux-lora/r2" in "".join(warnings)


@pytest.mark.parametrize("timeout", ["soon", -1, float("nan"), None, [1]])
def test_t2i_when_timeout_is_not_a_number_then_nothing_submitted(queue, timeout):
    with pytest.raises(BackendError, match="timeout must be a number"):
        generate("t2i", "a", backend="fal", timeout=timeout)
    assert queue.payloads == []


def test_t2i_when_one_job_fails_then_the_other_is_saved_and_reported(queue, tmp_path):
    queue.states[1] = {"status": "COMPLETED", "error": "NSFW"}
    with pytest.raises(BackendError) as caught:
        generate("t2i", "{a,b}", backend="fal", expand=True)
    message = str(caught.value)
    assert "fal-ai/flux-lora/r1: fal reports COMPLETED: NSFW" in message
    assert str(tmp_path / "a-b.png") in message


def test_t2i_when_second_submission_is_refused_then_first_id_is_reported(queue, wire):
    queue.refuse_after = 1
    with pytest.raises(BackendError, match=r"(?s)no balance.*Already submitted.*flux-lora/r1"):
        generate("t2i", "{a,b}", backend="fal", expand=True)
    assert len(wire.sent("POST")) == 2, "a refused job is not sent again"


def test_i2i_when_local_then_uploaded_and_when_url_then_used_directly(queue, uploads, png_file):
    generate("i2i", "a", backend="fal", images=png_file, strength=0.8)
    generate("i2i", "a", backend="fal", images=f"{CDN}/in.png", model="flux-lora-depth")
    assert uploads == [(PNG, "image/png")]
    assert queue.payloads == [
        ("fal-ai/flux-lora/image-to-image", {"prompt": "a", "image_url": f"{CDN}/upload-1", "strength": 0.8}),
        ("fal-ai/flux-lora-depth", {"prompt": "a", "image_url": f"{CDN}/in.png"}),
    ]


def test_i2i_when_full_endpoint_and_two_images_then_image_urls(queue):
    generate("i2i", "a", backend="fal", images=[f"{CDN}/1", f"{CDN}/2"], model="fal-ai/some/edit")
    assert queue.payloads[0] == ("fal-ai/some/edit", {"prompt": "a", "image_urls": [f"{CDN}/1", f"{CDN}/2"]})


def test_i2i_when_sdk_is_missing_then_extra_is_named_and_nothing_submitted(queue, monkeypatch, png_file):
    monkeypatch.setitem(sys.modules, "fal_client", None)
    with pytest.raises(BackendError, match=r"twat-genai\[fal\]"):
        generate("i2i", "a", backend="fal", images=png_file)
    assert queue.payloads == []


def test_i2i_when_upload_fails_then_nothing_submitted(queue, monkeypatch, png_file):
    def broken(key):
        raise OSError(f"disk {key}")

    monkeypatch.setitem(sys.modules, "fal_client", SimpleNamespace(SyncClient=broken))
    with pytest.raises(BackendError, match="nothing was submitted: disk") as caught:
        generate("i2i", "a", backend="fal", images=png_file)
    assert "fal-test-key" not in str(caught.value)
    assert queue.payloads == []


@pytest.mark.parametrize(
    ("operation", "model", "message"),
    [("t2i", "upscale-esrgan", "full endpoint ID or one of: flux-lora"), ("i2i", "nope", "upscale-clarity")],
)
def test_generate_when_model_does_not_fit_then_backend_error(operation, model, message):
    with pytest.raises(BackendError, match=message):
        generate(operation, "a", backend="fal", model=model, images=["x.png"] if operation == "i2i" else ())


# --- upscale and outpaint ---


def test_upscale_when_too_large_then_shrunk(queue, uploads, tmp_path):
    path = tmp_path / "large.png"
    path.write_bytes(real_png(3000, 1500))
    generate("i2i", "sharp", backend="fal", images=path, model="upscale-esrgan", scale=2)
    assert Image.open(BytesIO(uploads[0][0])).size == (2048, 1024)
    assert queue.payloads == [("fal-ai/esrgan", {"image_url": f"{CDN}/upload-1", "scale": 2})], "ESRGAN has no prompt"


def test_upscale_when_small_enough_then_original_is_uploaded(queue, uploads, tmp_path):
    path = tmp_path / "small.png"
    path.write_bytes(real_png(100, 50))
    generate("i2i", "sharp", backend="fal", images=path, model="upscale-clarity")
    assert uploads[0][0] == path.read_bytes()
    assert queue.payloads[0][1]["prompt"] == "sharp"


@pytest.fixture
def photo(tmp_path) -> str:
    path = tmp_path / "photo.png"
    path.write_bytes(real_png(100, 60))
    return str(path)


def test_outpaint_bria_when_sized_then_original_is_centred(queue, uploads, photo):
    generate("i2i", "beach", backend="fal", images=photo, model="outpaint-bria", size="200x100")
    assert queue.payloads == [
        (
            "fal-ai/bria/expand",
            {
                "prompt": "beach",
                "image_url": f"{CDN}/upload-1",
                "canvas_size": [200, 100],
                "original_image_size": [100, 60],
                "original_image_location": [50, 20],
            },
        )
    ]


def test_outpaint_bria_when_border_then_seam_is_repainted(queue, uploads, photo):
    result = generate("i2i", "beach", backend="fal", images=photo, model="outpaint-bria", size="200x100", border=10)
    endpoint, payload = queue.payloads[1]
    assert endpoint == "fal-ai/bria/genfill"
    assert payload == {"prompt": "beach", "image_url": f"{CDN}/1.png", "mask_url": f"{CDN}/upload-2"}
    assert result.urls == (f"{CDN}/2.png",)
    assert result.raw["seams"] == [{"job_id": "i2i:fal-ai/bria/genfill/r2", "endpoint": endpoint, "payload": payload}]


def test_outpaint_bria_when_seam_job_fails_then_plain_outpaint_is_kept(queue, uploads, photo):
    queue.states[2] = {"status": "COMPLETED", "error": "boom"}
    result = generate("i2i", "beach", backend="fal", images=photo, model="outpaint-bria", size="200x100", border=10)
    assert result.urls == (f"{CDN}/1.png",)
    queue.refuse_after = 3
    result = generate("i2i", "sea", backend="fal", images=photo, model="outpaint-bria", size="200x100", border=10)
    assert result.urls == (f"{CDN}/3.png",)


def test_outpaint_bria_when_seam_answer_lost_then_warning_is_accurate(queue, wire, uploads, photo, warnings):
    def respond(request):
        if request.method == "POST" and request.url.path.endswith("/genfill"):
            raise httpx.ReadTimeout("lost answer")
        return queue(request)

    wire.handler = respond
    result = generate("i2i", "beach", backend="fal", images=photo, model="outpaint-bria", size="200x100", border=10)
    assert result.urls == (f"{CDN}/1.png",) and len(wire.sent("POST")) == 2
    message = "".join(warnings)
    assert "may have been accepted" in message and "not submitted" not in message


def test_outpaint_bria_when_border_without_waiting_then_refused(queue, uploads, photo):
    with pytest.raises(BackendError, match="border needs wait"):
        generate("i2i", "a", backend="fal", images=photo, model="outpaint-bria", size="200x100", border=5, wait=False)
    assert (queue.payloads, uploads) == ([], [])


def test_outpaint_flux_when_sized_then_canvas_and_mask_are_uploaded(queue, uploads, photo):
    generate("i2i", "beach", backend="fal", images=photo, model="outpaint-flux", size="200x100")
    assert [Image.open(BytesIO(data)).size for data, _ in uploads] == [(200, 100), (200, 100)]
    assert queue.payloads[0][1]["mask_url"] == f"{CDN}/upload-2"


def test_outpaint_when_size_is_missing_or_too_small_then_backend_error(queue, uploads, photo):
    with pytest.raises(BackendError, match="needs size"):
        generate("i2i", "a", backend="fal", images=photo, model="outpaint-bria")
    for model in ("outpaint-bria", "outpaint-flux"):
        with pytest.raises(BackendError, match="larger than the target"):
            generate("i2i", "a", backend="fal", images=photo, model=model, size="50x50")
    assert (queue.payloads, uploads) == ([], [])


def test_i2i_when_dry_run_then_uploads_are_placeholders(wire, photo):
    result = generate("i2i", "a", backend="fal", images=photo, model="outpaint-flux", size="200x100", dry_run=True)
    assert result.raw["url"] == "https://queue.fal.run/fal-ai/flux-lora/inpainting"
    assert result.raw["payload"]["image_url"].startswith("<upload image/png")
    assert wire.requests == []


def test_inpaint_assets_when_transparent_then_painted_too():
    image = Image.new("RGBA", (20, 20), "red")
    image.paste((0, 0, 0, 0), (8, 8, 12, 12))
    buffer = BytesIO()
    image.save(buffer, "PNG")
    base, mask = (Image.open(BytesIO(data)) for data in canvas.inpaint_assets(buffer.getvalue(), (40, 40)))
    assert [mask.getpixel(at) for at in ((0, 0), (10, 10), (15, 15), (20, 20))] == [255, 255, 0, 255]
    assert base.getpixel((15, 15)) == (255, 0, 0, 255)


def test_seam_mask_when_drawn_then_white_only_along_the_edge():
    mask = Image.open(BytesIO(canvas.seam_mask((40, 40), (80, 80), 10)))
    assert [mask.getpixel((x, 40)) for x in (5, 12, 20, 25, 40)] == [0, 255, 255, 0, 0]
    with pytest.raises(BackendError, match="Cannot decode"):
        canvas.open_image(PNG)


# --- jobs ---


def test_job_url_when_sub_path_or_namespace():
    base = "https://queue.fal.run"
    assert jobs.job_url("fal-ai/flux-lora/image-to-image/abc") == f"{base}/fal-ai/flux-lora/requests/abc"
    assert jobs.job_url("workflows/me/flow/abc") == f"{base}/workflows/me/flow/requests/abc"
    for bad in ("", "abc", "fal-ai/abc", "fal-ai//abc", "fal-ai/app/"):
        with pytest.raises(BackendError, match="Not a fal job ID"):
            jobs.job_url(bad)


def test_query_when_malformed_then_backend_error(queue):
    for bad in ("", "42", "fal-ai/flux-lora/r1,", "unknown:fal-ai/flux-lora/r1"):
        with pytest.raises(BackendError, match="Not a fal job ID"):
            query("fal", bad)


def test_query_when_different_operations_then_rejected_before_fetch(queue, wire):
    with pytest.raises(BackendError, match="one operation"):
        query("fal", "t2i:fal-ai/flux-lora/r1,i2i:fal-ai/flux-lora/image-to-image/r2")
    assert not wire.requests


# --- LoRA ---


def test_lora_when_phrase_then_triggers_once_and_scales(queue):
    generate("t2i", "a cat", backend="fal", lora="shou_xin, Sketch Smudge")
    assert queue.payloads[0][1] == {
        "prompt": "shou_xin, Sketch Smudge, a cat",
        "loras": [
            {"path": "hassanelmghari/shou_xin", "scale": 1.0},
            {"path": "strangerzonehf/Flux-Sketch-Smudge-LoRA", "scale": 0.5},
        ],
    }


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("me/style:0.8", [("me/style", 0.8)]),
        ("https://hub.test/a.safetensors", [("https://hub.test/a.safetensors", 1.0)]),
        ("https://hub.test/a.safetensors:0.5; b/c", [("https://hub.test/a.safetensors", 0.5), ("b/c", 1.0)]),
        ([{"path": "a/b", "scale": 2}, "c/d", ["e/f:3"]], [("a/b", 2.0), ("c/d", 1.0), ("e/f", 3.0)]),
    ],
)
def test_lora_spec_forms(spec, expected):
    assert [(item["path"], item["scale"]) for item in loras.apply_loras(spec, "p")[0]] == expected


@pytest.mark.parametrize("spec", ["me/style:strong", 5, [None, 3], [{"scale": 1}], [{"path": "a", "scale": "x"}]])
def test_lora_when_invalid_then_nothing_submitted(queue, spec):
    with pytest.raises(BackendError):
        generate("t2i", "a", backend="fal", lora=spec)
    assert queue.payloads == []


def test_lora_library_when_overridden_then_used(monkeypatch, tmp_path):
    library = tmp_path / "loras.json"
    library.write_text('{"mine": [{"url": "me/mine", "scale": 0.4}]}')
    monkeypatch.setenv("TWAT_GENAI_LORA_LIB", str(library))
    assert loras.apply_loras("mine", "p") == ([{"path": "me/mine", "scale": 0.4}], "mine, p")
    library.write_text("{")
    with pytest.raises(BackendError, match="Cannot read LoRA library"):
        loras.load_library()


def test_lora_library_when_twat_os_has_one_then_used(monkeypatch, tmp_path):
    manager = SimpleNamespace(genai=SimpleNamespace(lora_dir=tmp_path))
    path_manager = SimpleNamespace(for_package=lambda name, *, create_dirs: manager)
    monkeypatch.setitem(sys.modules, "twat_os.paths", SimpleNamespace(PathManager=path_manager))
    assert loras.library_path() == loras.BUNDLED_LIBRARY
    (tmp_path / "loras.json").write_text("{}")
    assert loras.library_path() == tmp_path / "loras.json"


@pytest.mark.parametrize("stage", ["submission", "collection", "download"])
def test_expanded_jobs_when_interrupted_then_report_known_ids_and_unsaved_urls(queue, wire, warnings, stage):
    def respond(req):
        if (
            (stage == "submission" and req.method == "POST" and len(queue.payloads) == 1)
            or (stage == "collection" and req.url.path.endswith("/r2/status"))
            or (stage == "download" and req.url.path == "/2.png")
        ):
            raise KeyboardInterrupt
        return queue(req)

    wire.handler = respond
    with pytest.raises(KeyboardInterrupt):
        generate("t2i", "{a,b,c}", backend="fal", expand=True)
    message = "".join(warnings)
    assert "t2i:fal-ai/flux-lora/r1" in message
    if stage != "submission":
        assert "t2i:fal-ai/flux-lora/r2" in message and "t2i:fal-ai/flux-lora/r3" in message
    if stage == "collection":
        assert f"{CDN}/1.png" in message
    if stage == "download":
        assert f"{CDN}/1.png" not in message
        assert f"{CDN}/2.png" in message and f"{CDN}/3.png" in message


@pytest.mark.parametrize("stage", ["seam", "download"])
def test_outpaint_when_interrupted_then_report_both_jobs_and_finished_urls(
    queue, uploads, photo, warnings, wire, stage
):
    def respond(req):
        if req.url.path.endswith("/r2/status" if stage == "seam" else "/2.png"):
            raise KeyboardInterrupt
        return queue(req)

    wire.handler = respond
    with pytest.raises(KeyboardInterrupt):
        generate("i2i", "beach", backend="fal", images=photo, model="outpaint-bria", size="200x100", border=10)
    message = "".join(warnings)
    assert "i2i:fal-ai/bria/expand/r1" in message and "i2i:fal-ai/bria/genfill/r2" in message
    assert f"{CDN}/1.png" in message
    if stage == "download":
        assert f"{CDN}/2.png" in message


def test_generate_when_full_known_endpoint_mismatches_then_no_submission(queue, wire):
    with pytest.raises(BackendError, match="t2i"):
        generate("t2i", "cat", backend="fal", model="fal-ai/flux-lora/image-to-image")
    assert not wire.requests
