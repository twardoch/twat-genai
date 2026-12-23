# this_file: tests/test_local_prepared.py
"""Prepared runtimes use local weights, explicit installation and staged outputs."""

import json
import runpy
import subprocess
import sys
import urllib.request
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import PNG

RUNNERS = Path(__file__).parents[1] / "src/twat_genai/runners"


def load(monkeypatch: pytest.MonkeyPatch, name: str, *argv: str) -> SimpleNamespace:
    monkeypatch.syspath_prepend(str(RUNNERS))
    monkeypatch.setenv("TWAT_GENAI_MODELS", str(Path.cwd()))
    monkeypatch.setattr("_common.ROOT", Path.cwd())
    monkeypatch.setattr(sys, "argv", [name, *argv])
    return SimpleNamespace(**runpy.run_path(str(RUNNERS / f"{name}.py")))


def populate(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_anima_when_render_finishes_then_copies_only_comfy_output(monkeypatch: pytest.MonkeyPatch) -> None:
    image = {"filename": "render.png"}
    reply = {"status": {"status_str": "success"}, "outputs": {"9": {"images": [image]}}}
    responses = [{"prompt_id": "id"}, {"id": reply}]
    send = Mock(side_effect=(BytesIO(json.dumps(item).encode()) for item in responses))
    monkeypatch.setattr(urllib.request, "urlopen", send)
    runner = load(monkeypatch, "anima_gguf", "t2i", "--prompt", "fern", "--output", "result.png", "--steps", "4")
    for path in runner.WEIGHTS:
        populate(path)
    populate(runner.COMFY / "output/render.png", PNG)
    assert runner.main() == 0
    graph = json.loads(send.call_args_list[0].args[0].data)["prompt"]
    assert graph["4"]["inputs"]["text"] == "fern"
    assert graph["7"]["inputs"]["steps"] == 4
    assert Path("result.png").read_bytes() == PNG


def test_infinity_when_invoked_then_runtime_writes_temporary_path(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = load(monkeypatch, "infinity_gguf", "t2i", "--prompt", "fern", "--output", "result.png", "--pn", "1M")
    for path in (*runner.WEIGHTS, runner.PYTHON, runner.RUNTIME / runner.FILES[3]):
        populate(path)

    def invoke(command: list[str], *, cwd: Path, check: bool) -> None:
        assert cwd == runner.RUNTIME and check
        assert command[command.index("--pn") + 1] == "1M"
        assert command[command.index("--t5-gguf") + 1] == str(runner.WEIGHTS[1])
        stage = Path(command[command.index("--output") + 1])
        assert stage.is_absolute() and stage != Path("result.png").resolve()
        stage.write_bytes(PNG)

    monkeypatch.setattr(subprocess, "run", invoke)
    assert runner.main() == 0
    assert Path("result.png").read_bytes() == PNG


def test_mindview_when_serving_then_uses_local_link(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = load(monkeypatch, "mindview", "serve", "--port", "5100")
    populate(runner.ROOT / runner.REPO / runner.WEIGHT)
    populate(runner.UPSTREAM / "package.json")
    runner.MODEL_LINK.parent.mkdir(parents=True)
    runner.MODEL_LINK.symlink_to(Path.cwd() / "old-model.gguf")
    invoke = Mock()
    monkeypatch.setattr(subprocess, "run", invoke)
    assert runner.main() == 0
    assert runner.MODEL_LINK.samefile(runner.ROOT / runner.REPO / runner.WEIGHT)
    assert invoke.call_args.args[0] == ["pnpm", "dev", "--host", "127.0.0.1", "--port", "5100"]
    assert invoke.call_args.kwargs["env"]["MODELS"] == "local"


@pytest.mark.parametrize("runner", ["anima_gguf", "infinity_gguf", "mindview"])
def test_prepare_when_missing_weight_then_stops_before_checkout(monkeypatch: pytest.MonkeyPatch, runner: str) -> None:
    module = load(monkeypatch, runner, "prepare")
    with pytest.raises(FileNotFoundError, match=f"twat-genai local {runner.replace('_', '-')} download"):
        module.main()


def test_anima_when_preparing_then_keeps_pinned_templates_and_links_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = load(monkeypatch, "anima_gguf", "prepare")
    for path in runner.WEIGHTS:
        populate(path)
    populate(runner.COMFY / "requirements.txt", b"comfyui-workflow-templates==other\ntorch\n")
    pinned = Mock(side_effect=[runner.COMFY_SHA, runner.GGUF_SHA])
    monkeypatch.setattr(subprocess, "check_output", pinned)
    invoke = Mock()
    monkeypatch.setattr(subprocess, "run", invoke)
    assert runner.main() == 0
    commands = [call.args[0] for call in invoke.call_args_list]
    assert [cmd[-1] for cmd in commands if cmd[:2] == ["git", "checkout"]] == [runner.COMFY_SHA, runner.GGUF_SHA]
    assert any(cmd[-2:] == ["--no-deps", "comfyui-workflow-templates==0.11.70"] for cmd in commands)
    assert not any("comfyui-workflow-templates==other" in cmd for cmd in commands)
    assert (runner.COMFY / "models/vae" / runner.WEIGHTS[-1].name).samefile(runner.WEIGHTS[-1])


@pytest.mark.parametrize(("system", "expected"), [("nt", "Scripts/python.exe"), ("posix", "bin/python")])
def test_venv_python_when_system_differs_then_use_its_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str, expected: str
) -> None:
    from twat_genai.runners import _common

    with monkeypatch.context() as patch:
        patch.setattr(_common.os, "name", system)
        found = _common.venv_python(tmp_path)
    assert found == tmp_path / expected
