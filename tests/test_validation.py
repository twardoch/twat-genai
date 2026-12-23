# this_file: tests/test_validation.py
"""Quotio model and option checks run before reading inputs or submitting."""

import pytest

from twat_genai import BackendError, generate, list_models


def test_grok_models_when_listed_then_operations_match_media_type():
    models = {item["id"]: item["operations"] for item in list_models("quotio-grok")}
    assert models["grok-imagine-image-quality"] == ["t2i", "i2i"]
    assert models["grok-imagine-video-1.5-lite"] == ["t2v", "i2v"]


@pytest.mark.parametrize(
    ("operation", "model"),
    [("t2i", "grok-imagine-video"), ("i2v", "grok-imagine-image"), ("t2i", "custom-Video")],
)
def test_grok_when_model_mismatches_operation_then_no_request(wire, monkeypatch, operation, model):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    images = ["https://input.test/image.png"] if operation == "i2v" else []
    with pytest.raises(BackendError, match=operation):
        generate(operation, "waves", backend="quotio-grok", images=images, model=model)
    assert not wire.requests


@pytest.mark.parametrize("options", [{"mask": "mask.png"}, {"n": 3}])
def test_nano_when_option_unsupported_then_no_request(wire, monkeypatch, options):
    monkeypatch.setenv("QUOTIO_API_KEY", "q-key")
    with pytest.raises(BackendError, match=next(iter(options))):
        generate("i2i", "waves", backend="quotio-nano", images="https://input.test/image.png", **options)
    assert not wire.requests
