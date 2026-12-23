# this_file: tests/test_local_bonsai.py
"""Exercise Bonsai dispatch with dummy weights and no inference runtime."""

import importlib
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import real_png

LoadRunner = Callable[..., ModuleType]
RUNNERS = Path(__file__).resolve().parents[1] / "src/twat_genai/runners"


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LoadRunner:
    monkeypatch.syspath_prepend(str(RUNNERS))
    monkeypatch.setenv("TWAT_GENAI_MODELS", str(tmp_path))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    def load(name: str, *argv: str) -> ModuleType:
        monkeypatch.setattr(sys, "argv", [name, *argv])
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "ROOT", tmp_path)
        return module

    return load


def fake_weights(module: ModuleType, model: str) -> None:
    Path("sd").touch(mode=0o755)
    for repo, filename in module.MODELS[model]["files"]:
        path = Path(repo) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")


def test_bonsai_gguf_when_tokforge_flat_then_keep_previous(runner: LoadRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    module = runner(
        "bonsai_gguf",
        "t2i",
        "--prompt=forest",
        "--model=tokforge-bonsai-tq2",
        "--sd-cli=./sd",
        "--output=result.png",
        "--overwrite",
    )
    fake_weights(module, module.TOKFORGE)
    Path("result.png").write_bytes(b"previous")

    def render(cmd: list[str], **kwargs: object) -> None:
        assert cmd[cmd.index("--steps") + 1] == "2"
        assert cmd[cmd.index("--flow-shift") + 1] == "3"
        Path(cmd[cmd.index("-o") + 1]).write_bytes(real_png(32, 32))

    monkeypatch.setattr(subprocess, "run", render)
    with pytest.raises(RuntimeError, match="flat image"):
        module.main()
    assert Path("result.png").read_bytes() == b"previous"


def test_bonsai_gguf_when_editing_then_stages_sd_cli_output(
    runner: LoadRunner, monkeypatch: pytest.MonkeyPatch, png_file: str
) -> None:
    Path("prompt").write_text("snow")
    module = runner(
        "bonsai_gguf",
        "i2i",
        "--prompt=forest",
        "--file_prompt=prompt",
        "--image",
        png_file,
        "--output=result.png",
        "--seed=7",
        "--dim=2:1",
        "--offload_to_cpu=fAlSe",
        "--threads=3",
        "--sd_cli=./sd",
    )
    fake_weights(module, module.DEFAULT_MODEL)

    def render(cmd: list[str], **kwargs: object) -> None:
        assert cmd[cmd.index("-p") + 1] == "snow\n\nforest"
        assert cmd[cmd.index("--steps") + 1] == "8"
        assert cmd[cmd.index("-H") + 1] == "512"
        assert cmd[cmd.index("-i") + 1] == png_file
        assert "--offload-to-cpu" not in cmd
        temp = Path(cmd[cmd.index("-o") + 1])
        assert temp != Path("result.png").resolve()
        temp.write_bytes(b"result")

    monkeypatch.setattr(subprocess, "run", render)
    assert module.main() == 0
    assert Path("result.png").read_bytes() == b"result"


def test_bonsai_mlx_when_llm_missing_then_names_download(runner: LoadRunner) -> None:
    module = runner("bonsai_mlx", "enhance", "--prompt=forest")
    with pytest.raises(FileNotFoundError, match="twat-genai local bonsai-mlx download --llm"):
        module.main()


def test_bonsai_mlx_when_checkpoint_present_then_loads_offline(
    runner: LoadRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = runner(
        "bonsai_mlx", "t2i", "--model_path=local", "--prompt=forest", "--output=result.png", "--low_ram=false"
    )
    Path("local").mkdir()
    Path("local/model.safetensors").write_bytes(b"fixture")
    loader = Mock()
    monkeypatch.setitem(sys.modules, "mflux.models.bonsai_image", SimpleNamespace(BonsaiImage=loader))
    monkeypatch.setitem(sys.modules, "mflux.models.common.config", SimpleNamespace(ModelConfig=Mock()))
    loader.return_value.generate_image.return_value.save.side_effect = lambda path, **kw: Path(path).write_bytes(
        b"test"
    )
    assert module.run_cli(module.main) == 0
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert Path(loader.call_args.kwargs["model_path"]).resolve() == Path("local").resolve()
    assert loader.return_value.generate_image.call_args.kwargs["num_inference_steps"] == 4
    assert Path("result.png").read_bytes() == b"test"


def test_bonsai_mlx_when_incomplete_shards_then_names_download(
    runner: LoadRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = runner("bonsai_mlx", "t2i", "--model-path=local", "--prompt=forest")
    monkeypatch.setitem(sys.modules, "mflux", None)
    Path("local").mkdir()
    Path("local/model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"first.safetensors","b":"second.safetensors"}}'
    )
    Path("local/first.safetensors").write_bytes(b"fixture")
    with pytest.raises(FileNotFoundError, match="twat-genai local bonsai-mlx download --model bonsai-image-ternary"):
        module.main()


@pytest.mark.parametrize("target", ["direct", "final", "default", "index"])
def test_bonsai_mlx_when_output_aliases_enhancer_then_stop_before_loading(
    runner: LoadRunner, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    output = "stage.png" if target == "final" else "forest.png"
    options = [] if target == "default" else [f"--output={output}"]
    module = runner("bonsai_mlx", "t2i", "--model-path=local", "--prompt=forest", "--enhance", "--overwrite", *options)
    Path("local").mkdir()
    Path("local/model.safetensors").write_bytes(b"fixture")
    shard = Path(module.LLM_REPOS[1]) / "model.safetensors"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"weights")
    protected = shard
    if target == "index":
        protected = shard.with_suffix(".safetensors.index.json")
        protected.write_text('{"weight_map":{"a":"model.safetensors"}}')
    Path("forest.png").hardlink_to(protected)
    if target == "final":
        monkeypatch.setenv("TWAT_GENAI_OUTPUT", "forest.png")
    load = Mock(side_effect=AssertionError("enhancement started"))
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=load, generate=Mock()))
    monkeypatch.setattr(module, "render", Mock(side_effect=AssertionError("render started")))
    with pytest.raises(ValueError, match="same file"):
        module.main()
    assert shard.read_bytes() == b"weights" and protected.samefile("forest.png")
