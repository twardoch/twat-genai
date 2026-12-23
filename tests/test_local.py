# this_file: tests/test_local.py
"""Run the public local route offline, including the scripts in a built wheel."""

import os
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from tests.conftest import PNG
from twat_genai import BackendError, generate, list_models
from twat_genai import __main__ as cli

PROJECT = Path(__file__).resolve().parents[1]
RUNNERS = PROJECT / "src/twat_genai/runners"
GENERATORS = {
    "anima-gguf",
    "bonsai-gguf",
    "bonsai-mlx",
    "infinity-gguf",
    "lens-mlx",
    "qwen-funacc",
    "qwen-gguf",
    "qwen-mlx",
    "supra-onnx",
    "zimage-ios",
}
ALL = GENERATORS | {"qwen-pe", "mindview"}


def script(name: str) -> Path:
    return RUNNERS / (name.replace("-", "_") + ".py")


def test_local_catalogue_and_preview_when_no_models_then_no_process(png_file: str) -> None:
    assert {row["id"] for row in list_models("local")} == GENERATORS
    prompt = "--help ; $(echo x)"
    result = generate(
        "i2i",
        prompt,
        backend="local",
        model="qwen-gguf:uc-q5_k_m",
        images=png_file,
        output="out.png",
        dry_run=True,
        cfg_scale=1.5,
        enhance=False,
    )
    assert result.raw["payload"] == [
        "uv",
        "run",
        "--script",
        str(script("qwen-gguf")),
        "i2i",
        f"--prompt={prompt}",
        f"--image={png_file}",
        "--model=uc-q5_k_m",
        "--cfg-scale=1.5",
        "--enhance=false",
        "--output=out.png",
    ]


@pytest.mark.parametrize("model", ["mindview", "qwen-pe", "../bad", "supra-onnx", "qwen-mlx:bad"])
def test_local_when_unsupported_edit_then_refused(model: str, png_file: str) -> None:
    with pytest.raises(BackendError):
        generate("i2i", "x", backend="local", model=model, images=png_file, dry_run=True)


@pytest.mark.parametrize(
    "params", [{"out": "bad"}, {"image": "bad"}, {"dry-run": True}, {"seed=bad": 7}, {"steps": []}]
)
def test_local_when_options_could_override_paths_then_refused(params: dict) -> None:
    with pytest.raises(BackendError):
        generate("t2i", "a", backend="local", dry_run=True, **params)


@pytest.mark.parametrize(
    "model,params",
    [
        ("supra-onnx", {"bogus": 1}),
        ("supra-onnx", {"steps": 0}),
        ("supra-onnx", {"cfg": -1}),
        ("anima-gguf", {"port": 8188}),  # serve only
        ("anima-gguf", {"server": "file:///tmp"}),
        ("bonsai-gguf", {"strength": 0.5}),  # i2i only
        ("bonsai-mlx", {"max_tokens": 1}),  # enhance only
        ("bonsai-mlx:unknown", {}),
        ("infinity-gguf", {"pn": "bad"}),
        ("lens-mlx", {"quantize": 7}),
        ("lens-mlx", {"seed": 1.5}),
        ("qwen-funacc", {"device": "bad"}),
        ("qwen-gguf:unknown", {}),
        ("qwen-gguf", {"dim": "bad"}),
        ("qwen-gguf", {"dim": "31x256"}),
        ("qwen-gguf:viggle-q4_k_m", {"lora": "pruna-5"}),
        ("qwen-gguf", {"lora": "pruna-5", "steps": 6}),
        ("qwen-gguf", {"lora": "bad"}),
        ("qwen-gguf", {"cfg_scale": "bad"}),
        ("qwen-mlx", {"enhance": "yes"}),
        ("zimage-ios", {"steps": False}),
    ],
)
def test_local_preview_when_runner_refuses_option_then_no_process(model: str, params: dict) -> None:
    with pytest.raises(BackendError):
        generate("t2i", "oak", backend="local", model=model, dry_run=True, **params)


def test_local_when_child_succeeds_then_publish_without_clobbering_inputs(
    png_file: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def render(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert argv[:5] == ["uv", "run", "--script", str(script("qwen-gguf")), "i2i"]
        env = kwargs["env"]
        assert env["HF_HUB_OFFLINE"] == env["UV_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        stage = Path(argv[-1].removeprefix("--output="))
        assert not stage.exists() and stage != Path("input.png").resolve()
        stage.write_bytes(PNG)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", render)
    target = Path("alias.png")
    target.hardlink_to(png_file)
    with pytest.raises(BackendError, match="same file"):
        generate("i2i", "input", backend="local", images=png_file, output=target, overwrite=True)
    result = generate("i2i", "input", backend="local", images=png_file, overwrite=True)
    assert result.files == (Path.cwd() / "input-2.png",)
    assert result.files[0].read_bytes() == PNG
    assert target.samefile(png_file)


def test_local_when_child_fails_then_exit_status_and_no_partial(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    Path("keep.png").write_bytes(b"old")

    def fail(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        Path(argv[-1].removeprefix("--output=")).write_bytes(b"partial")
        return subprocess.CompletedProcess(argv, 17, "", "run twat-genai local supra-onnx download")

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "twat-genai",
            "generate",
            "t2i",
            "--backend=local",
            "--model=supra-onnx",
            "--prompt=hello",
            "--output=keep.png",
            "--overwrite=true",
            "--dry_run=false",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 17
    assert "twat-genai local supra-onnx download" in capsys.readouterr().err
    assert list(Path.cwd().iterdir()) == [Path.cwd() / "keep.png"]
    assert Path("keep.png").read_bytes() == b"old"


def test_local_when_forwarding_then_preserve_arguments_and_status(monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["mindview", "serve", "--host", "127.0.0.1", "--port=0051"]
    child = Mock(return_value=subprocess.CompletedProcess([], 23))
    monkeypatch.setattr(subprocess, "run", child)
    for entry, prefix in [(cli.main, ["local"]), (cli.cmd_local, [])]:
        monkeypatch.setattr(sys, "argv", ["cli", *prefix, *args])
        with pytest.raises(SystemExit) as status:
            entry()
        assert status.value.code == 23
        assert child.call_args.args[0] == ["uv", "run", "--script", str(script("mindview")), *args[1:]]
        assert not child.call_args.kwargs.get("shell")


def test_model_root_when_overrides_then_first_nonempty(monkeypatch: pytest.MonkeyPatch) -> None:
    from platformdirs import user_data_dir

    from twat_genai.backends.local import model_root

    monkeypatch.delenv("TWAT_GENAI_MODELS", raising=False)
    monkeypatch.delenv("LMSTUDIO_MODELS", raising=False)
    assert model_root() == Path(user_data_dir("twat")) / "models"
    monkeypatch.setenv("LMSTUDIO_MODELS", "studio")
    assert model_root() == Path.cwd() / "studio"
    monkeypatch.setenv("TWAT_GENAI_MODELS", "~/mine")
    assert model_root() == Path.home() / "mine"


@pytest.mark.parametrize("name", sorted(ALL))
def test_runner_when_weights_missing_then_exact_download(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    path = script(name)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("TWAT_GENAI_MODELS", str(Path.cwd()))
    monkeypatch.syspath_prepend(str(RUNNERS))
    monkeypatch.delitem(sys.modules, "_common", raising=False)
    for module in ["transformers", "numpy", "torch", "mlx", "mlx_vlm", "huggingface_hub", "mflux", "onnxruntime"]:
        monkeypatch.setitem(sys.modules, module, None)
    args = ["serve", "--port=3999"] if name == "mindview" else ["t2i", "--prompt=oak"]
    if name in GENERATORS:
        args += ["--output=tree.png", "--overwrite=fALse"]
    monkeypatch.setattr(sys, "argv", [str(path), *args])
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(path), run_name="__main__")
    assert status.value.code == 1
    assert f"twat-genai local {name} download" in capsys.readouterr().err
    assert not Path("tree.png").exists()


def test_wheel_when_built_then_contains_isolated_scripts_and_helper(tmp_path: Path) -> None:
    from hatchling.builders.wheel import WheelBuilder

    # Only replace VCS versioning. Tests cannot start Git or rewrite the checkout.
    config = tomllib.loads((PROJECT / "pyproject.toml").read_text())
    config["project"].pop("dynamic")
    config["project"]["version"] = "3.0.0"
    del config["tool"]["hatch"]["build"]["hooks"]["vcs"]
    wheel = next(WheelBuilder(str(PROJECT), config=config).build(directory=str(tmp_path)))
    with ZipFile(wheel) as archive:
        assert "twat_genai/runners/_common.py" in archive.namelist()
        for name in sorted(ALL):
            content = archive.read(f"twat_genai/runners/{script(name).name}").decode()
            content = content.replace("\r\n", "\n")  # Git may check out CRLF on Windows.
            block = content.split("# /// script\n")[1].split("# ///\n")[0]
            assert all(line.startswith("# ") for line in block.splitlines())
            metadata = tomllib.loads("\n".join(line[2:] for line in block.splitlines()))
            assert isinstance(metadata["dependencies"], list)
            compile(content, str(script(name)), "exec")


def test_sd_cli_when_not_on_path_then_ignore_working_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    from twat_genai.runners import _common

    monkeypatch.setattr(_common, "ROOT", Path.cwd())
    monkeypatch.delenv("SD_CLI", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    Path("sd").touch(mode=0o755)
    with pytest.raises(FileNotFoundError):
        _common.find_sd_cli(None)
    assert _common.find_sd_cli("sd") == str(Path("sd").absolute())


def test_generate_when_destination_aliases_implicit_weight_then_no_render(monkeypatch: pytest.MonkeyPatch) -> None:
    from twat_genai.runners._common import require_weights

    weight = Path("model.onnx")
    weight.write_bytes(b"weights")
    target = Path("alias.png")
    target.hardlink_to(weight)

    def run(argv: list[str], env: dict[str, str], **kwargs: object) -> subprocess.CompletedProcess:
        monkeypatch.setattr(os, "environ", env)
        with pytest.raises(ValueError, match="same file"):
            require_weights([weight], "supra-onnx")
        return subprocess.CompletedProcess(argv, 1, "", "same file")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(BackendError, match="same file"):
        generate("t2i", "test", backend="local", model="supra-onnx", output=target, overwrite=True)
    assert target.samefile(weight) and target.read_bytes() == b"weights"


def test_enhancer_when_environment_missing_then_mode_specific_download(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from argparse import Namespace

    from twat_genai.runners._common import enhance_prompt, run_cli

    error = subprocess.CalledProcessError(2, ["uv"], stderr="offline")
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=error))
    assert run_cli(lambda: enhance_prompt(Namespace(prompt="forest", command="i2i", image="input.png"))) == 2
    assert "twat-genai local qwen-pe download --mode i2i" in capsys.readouterr().err


def test_staged_output_when_alias_or_failed_rename_then_no_damage(
    monkeypatch: pytest.MonkeyPatch, png_file: str
) -> None:
    from twat_genai.runners._common import staged_output

    target = Path("test.png")
    target.symlink_to(png_file)
    with pytest.raises(ValueError, match="same file"), staged_output(target, True, png_file):
        pytest.fail("render started on an input")
    assert target.is_symlink() and target.read_bytes() == PNG
    other = Path("fresh.png")
    monkeypatch.setattr(Path, "replace", Mock(side_effect=OSError("cannot publish")))
    with pytest.raises(OSError, match="cannot publish"), staged_output(other, False) as temp:
        temp.write_bytes(PNG)
    assert not other.exists()


@pytest.mark.parametrize("value,status", [("no", 2), ("FaLsE", 0)])
def test_zimage_when_preview_then_validate_booleans(
    value: str, status: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    path = script("zimage-ios")
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.syspath_prepend(str(RUNNERS))
    monkeypatch.setattr(
        sys,
        "argv",
        [str(path), "t2i", "--prompt=cloud", "--output=a.png", "--steps=7", "--dry-run=true", f"--overwrite={value}"],
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(path), run_name="__main__")
    assert exc.value.code == status
    out, err = capsys.readouterr()
    if status:
        assert "true or false" in err
    else:
        assert "--steps 7 --cfg-scale 1.0" in out and "ae.safetensors" in out
