# this_file: tests/test_cli.py
"""The Fire CLI, and what an install with only core dependencies can do."""

from __future__ import annotations

import importlib
import json
import re
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

import twat_genai
from twat_genai import __main__ as cli
from twat_genai import api
from twat_genai.backends.base import MediaResult
from twat_genai.backends.registry import BACKENDS


@pytest.fixture
def run(monkeypatch, capsys):
    """Run an entry point with arguments and return ``(exit code, stdout, stderr)``."""

    def _run(*args: str, entry=cli.main):
        monkeypatch.setattr(sys, "argv", ["twat-genai", *args])
        code = 0
        try:
            entry()
        except SystemExit as leaving:
            code = leaving.code or 0
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return _run


@pytest.fixture
def calls(monkeypatch):
    """Record calls to ``api.generate`` instead of running a backend."""
    recorded = []

    def generate(*args, **kwargs):
        recorded.append((args, kwargs))
        return MediaResult(kwargs["backend"], args[0], files=(Path("x.png"),), raw={"image": "A" * 5000})

    monkeypatch.setattr(api, "generate", generate)
    return recorded


def test_generate_when_all_options_then_strings_stay_strings(run, calls, tmp_path):
    prompt_file = tmp_path / "p.txt"
    prompt_file.write_text("from file")
    code, out, _ = run(
        *("generate", "i2i", "--prompt", "123", "--prompt-file", str(prompt_file), "--backend=fal", "--model", "1e5"),
        *("--images", "a.png,b.png", "--output=7", "--overwrite", "--dry-run"),
        "--params",
        '{"num_images":2,"size":"1024x768"}',
    )
    assert code == 0
    args, kwargs = calls[0]
    assert args == ("i2i", "from file\n\n123")
    assert kwargs == {
        "backend": "fal",
        "images": ["a.png", "b.png"],
        "model": "1e5",
        "output": "7",
        "overwrite": True,
        "dry_run": True,
        "num_images": 2,
        "size": "1024x768",
    }
    printed = json.loads(out)
    assert printed["files"] == ["x.png"]
    assert len(printed["raw"]["image"]) < 100, "base64 is shortened for the terminal"


def test_generate_when_lowercase_booleans_then_not_truthy_strings(run, calls):
    code, _, _ = run(
        *(
            "generate",
            "t2i",
            "--prompt=true",
            "--backend=fal",
            "--overwrite=false",
            "--dry_run=false",
            "--verbose=FaLsE",
        ),
        '--params={"expand":false,"wait":false,"sync_mode":true,"quality":"high"}',
    )
    args, kwargs = calls[0]
    assert (code, args) == (0, ("t2i", "true")), "a prompt is never turned into a boolean"
    assert (kwargs["overwrite"], kwargs["dry_run"], kwargs["expand"], kwargs["wait"]) == (False,) * 4
    assert (kwargs["sync_mode"], kwargs["quality"]) == (True, "high")


@pytest.mark.parametrize("flag", ["--overwrite=no", "--dry_run=yes", "--verbose=1", "--dry-run=0", "--overwrite="])
def test_generate_when_invalid_boolean_then_no_call(run, calls, flag):
    code, out, err = run("generate", "t2i", "--prompt=x", "--backend=fal", flag)
    assert (code, out, calls) == (2, "", []), "invalid booleans must fail before dispatch"
    assert "true" in err and "false" in err


@pytest.mark.parametrize("entry", [cli.main, twat_genai.main, cli.cmd_generate])
@pytest.mark.parametrize("flag", ["--dryrun", "--overwite", "--size=1024x768", "--quality", "--unknown", "-z", "-p"])
def test_generate_when_unknown_option_then_no_call(run, calls, entry, flag):
    verb = ["generate"] if entry is not cli.cmd_generate else []
    code, out, err = run(*verb, "t2i", "--prompt=x", "--backend=fal", flag, entry=entry)
    assert (code, out, calls) == (2, "", []), "unexpected flags must never submit a job"
    assert flag.partition("=")[0] in err and "Unknown option" in err


@pytest.mark.parametrize(
    "params", ["bad", "null", "[]", '{"backend":"fal"}', '{"dry_run":false}', '{"overwrite":true}']
)
def test_generate_when_invalid_params_then_no_call(run, calls, params):
    code, out, err = run("generate", "t2i", "--prompt=x", "--backend=fal", "--params", params)
    assert (code, out, calls) == (1, "", []), "backend values must not override built-in options"
    assert "--params" in err


@pytest.mark.parametrize(
    ("value", "images"),
    [
        (None, []),
        ("https://a.test/x?size=1,2", ["https://a.test/x?size=1,2"]),
        ("a.png, b.png", ["a.png", "b.png"]),
        ('["u","v"]', ["u", "v"]),
        ("001_23", ["001_23"]),
    ],
)
def test_generate_when_given_images_then_paths_are_preserved(run, calls, value, images):
    options = [] if value is None else ["--images", value]
    code, _, err = run("generate", "i2i", "--prompt=x", "--backend=fal", *options)
    assert code == 0, err
    assert calls[0][1]["images"] == images


def test_generate_when_numeric_paths_then_command_preserves_them(run, calls):
    Path("001_2").write_text("a cat")
    code, _, err = run(
        "i2i",
        "--prompt-file=001_2",
        "--images=0012e5",
        "--output=001_7",
        "--backend=fal",
        "--dry-run=false",
        "--overwrite=false",
        entry=cli.cmd_generate,
    )
    assert code == 0, err
    args, kwargs = calls[0]
    assert args == ("i2i", "a cat")
    assert kwargs["images"] == ["0012e5"] and kwargs["output"] == "001_7"
    assert kwargs["dry_run"] is False and kwargs["overwrite"] is False


@pytest.mark.parametrize("flag", ["--help", "-h"])
@pytest.mark.parametrize("entry", [cli.main, twat_genai.main, cli.cmd_generate])
def test_generate_when_help_is_last_then_nothing_runs(run, calls, flag, entry):
    verb = ["generate"] if entry is not cli.cmd_generate else []
    code, out, err = run(*verb, "t2i", "--prompt=a", "--backend=fal", flag, entry=entry)
    assert code == 0
    assert "OPERATION" in out + err
    assert calls == [], "--help must never reach a paid backend"


def test_generate_when_backend_is_missing_or_fails_then_message_on_stderr(run):
    code, out, err = run("generate", "t2v", "--prompt=a")
    assert (code, out) == (1, "")
    assert "Choose a --backend for t2v: " in err
    code, _, err = run("generate", "t2i", "--prompt=a", "--backend=openai")
    assert code == 1
    assert err.startswith("Error: No API key. Set OPENAI_API_KEY")


def test_listing_verbs_print_json(run):
    assert [entry["name"] for entry in json.loads(run("backends")[1])] == sorted(BACKENDS)
    assert [entry["name"] for entry in json.loads(run("backends", "t2v")[1])] == [
        name for name, spec in sorted(BACKENDS.items()) if "t2v" in spec.operations
    ]
    assert json.loads(run("models", "fal")[1])[0]["id"] == "flux-lora"
    assert run("models", "nope")[0] == 1


def test_query_when_numeric_id_then_kept_as_text(run, monkeypatch):
    seen = []

    def query(backend, job_id, *, output=None, overwrite=False):
        seen.append((job_id, output, overwrite))
        return MediaResult(backend, "t2v", job_id=job_id)

    monkeypatch.setattr(api, "query", query)
    code, out, _ = run("query", "fal", "0012e5", "--output=7", "--overwrite=false")
    assert (code, seen) == (0, [("0012e5", "7", False)])
    assert json.loads(out)["job_id"] == "0012e5"
    assert run("fal", "R", "--overwrite=TrUe", entry=cli.cmd_query)[0] == 0
    assert seen[-1] == ("R", None, True)
    assert run("query", "fal", "R", "--overwrite=no")[0] == 2
    assert len(seen) == 2, "invalid overwrite must not reach query"


def test_version_and_package_main(run):
    assert re.match(r"\d+\.\d+", run("version")[1])
    assert "generate" in "".join(run("--help", entry=twat_genai.main)[1:])


@pytest.mark.parametrize("flag, expected", [("--help", 0), ("--unknown", 2), ("--dry-run=no", 2)])
def test_service_when_help_or_invalid_then_no_tool_run(run, flag, expected):
    args = ("pika", "run", "generate", '--params={"prompt":"test"}', flag)
    with patch("subprocess.run") as child:
        for entry, prefix in [(cli.main, ("service",)), (cli.cmd_service, ())]:
            code, out, err = run(*prefix, *args, entry=entry)
            assert code == expected and (out or err)
        child.assert_not_called()


@pytest.mark.parametrize(("entry", "prefix"), [(cli.main, ["local"]), (cli.cmd_local, [])])
def test_local_when_help_after_separator_then_forward_literally(run, entry, prefix):
    args = ("t2i", "--prompt", "oak", "--", "--help")
    with patch("twat_genai.backends.local.run_local", return_value=23) as runner:
        code, _, err = run(*prefix, "qwen-gguf", *args, entry=entry)
    assert code == 23, err
    runner.assert_called_once_with("qwen-gguf", args)


def test_scripts_when_declared_then_match_the_verbs():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    verbs = {name.removeprefix("twat-genai-"): target for name, target in project["scripts"].items()}
    assert verbs.pop("twat-genai").endswith(":main")
    assert set(verbs) == set(cli.COMMANDS)
    assert all(callable(getattr(cli, target.partition(":")[2])) for target in verbs.values())


@pytest.fixture
def fresh_package(monkeypatch):
    """Exercise cold imports with the network and process guards still active."""
    for name in ("PIL", "fal_client", "twat_os", "openai", "google", "twat_image", "twat_video", "numpy"):
        monkeypatch.setitem(sys.modules, name, None)
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "twat_genai" or name.startswith("twat_genai."):
                del sys.modules[name]
        yield importlib.import_module("twat_genai")


@pytest.mark.parametrize("args", [["--help"], ["generate", "--help"], ["backends"], ["models", "fal"]])
def test_cli_when_only_core_dependencies_then_works(args, run, fresh_package):
    for backend in fresh_package.list_backends():
        fresh_package.get_backend(backend["name"])
    code, out, err = run(*args, entry=fresh_package.main)
    assert code == 0, err
    assert out + err


def test_import_when_package_loaded_then_no_backend_is(fresh_package):
    assert {name for name in sys.modules if name.startswith("twat_genai.backends.")} == {
        "twat_genai.backends.base",
        "twat_genai.backends.registry",
    }


def test_module_when_help_follows_full_command_then_no_generation(run, fresh_package):
    with patch("twat_genai.api.generate") as generate:
        code, out, err = run(
            "generate",
            "t2i",
            "--backend=fal",
            "--prompt=x",
            "--help",
            entry=lambda: runpy.run_module("twat_genai", run_name="__main__"),
        )
    assert code == 0 and "OPERATION" in out, err
    generate.assert_not_called()


def test_wire_when_python_is_allowlisted_then_still_blocked(wire):
    wire.allowed_cli = [sys.executable, "-c", "pass"]
    with pytest.raises(AssertionError, match="child process"):
        sys.audit("subprocess.Popen", sys.executable, wire.allowed_cli, None, None)


def test_wire_when_launching_child_then_blocked():
    with pytest.raises(AssertionError, match="child process"):
        subprocess.run(["nonexistent-test-executable"], check=True)


@pytest.mark.parametrize(
    "args",
    [
        ["-", "generate", "t2i", "--backend=fal", "--prompt=x", "--dryrun"],
        ["generate", "t2i", "--backend=fal", "--prompt=x", "-", "--dry-run"],
    ],
)
def test_generate_when_fire_separator_would_hide_flags_then_no_call(run, calls, args):
    code, out, _ = run(*args)
    assert (code, out, calls) == (2, "", []), "Fire separators must never hide safety flags"


def test_generate_when_output_aliases_prompt_file_then_no_submission(run, tmp_path, wire):
    source = tmp_path / "prompt.txt"
    source.write_text("a cat")
    target = tmp_path / "out.png"
    target.hardlink_to(source)
    code, _, err = run(
        "generate", "t2i", "--backend=gemini", f"--prompt_file={source}", f"--output={target}", "--overwrite"
    )
    assert code == 1 and "same file" in err
    assert not wire.requests and target.samefile(source)


def test_generate_when_prompt_file_occupies_generated_name_then_preserve_it(run, tmp_path, wire, monkeypatch):
    import httpx

    source = tmp_path / "a-cat.png"
    source.write_text("a cat")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    wire.handler = lambda req: httpx.Response(200, json={"data": [{"b64_json": "YWJj"}]})
    code, out, _ = run("generate", "t2i", "--backend=openai", f"--prompt_file={source}", "--overwrite")
    assert code == 0 and json.loads(out)["files"] == [str(tmp_path / "a-cat-2.png")]
    assert source.read_text() == "a cat"
    assert json.loads(wire.requests[0].content) == {"prompt": "a cat", "model": "gpt-image-2"}
