# this_file: tests/test_cli.py
"""The Fire CLI, and what an install with only core dependencies can do."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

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
        *("--images", "a.png,b.png", "--output=7", "--overwrite", "--dry-run", "--num-images=2", "--size=1024x768"),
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
        *("generate", "t2i", "--prompt=true", "--backend=fal", "--overwrite=false", "--dry-run=FALSE"),
        *("--expand=false", "--wait=false", "--sync-mode=true", "--quality=high"),
    )
    args, kwargs = calls[0]
    assert (code, args) == (0, ("t2i", "true")), "a prompt is never turned into a boolean"
    assert (kwargs["overwrite"], kwargs["dry_run"], kwargs["expand"], kwargs["wait"]) == (False,) * 4
    assert (kwargs["sync_mode"], kwargs["quality"]) == (True, "high")


@pytest.mark.parametrize(
    ("value", "images"),
    [
        (None, []),
        ("https://a.test/x?size=1,2", ["https://a.test/x?size=1,2"]),
        ("a.png, b.png", ["a.png", "b.png"]),
        (["u", "v"], ["u", "v"]),
    ],
)
def test_image_list(value, images):
    assert cli._image_list(value) == images


@pytest.mark.parametrize("flag", ["--help", "-h"])
@pytest.mark.parametrize("entry", [cli.main, cli.cmd_generate])
def test_generate_when_help_is_last_then_nothing_runs(run, calls, flag, entry):
    verb = ["generate"] if entry is cli.main else []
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

    def query(backend, job_id):
        seen.append(job_id)
        return MediaResult(backend, "t2v", job_id=job_id)

    monkeypatch.setattr(api, "query", query)
    code, out, _ = run("query", "fal", "0012e5")
    assert (code, seen) == (0, ["0012e5"])
    assert json.loads(out)["job_id"] == "0012e5"


def test_version_and_package_main(run):
    assert re.match(r"\d+\.\d+", run("version")[1])
    assert "generate" in "".join(run("--help", entry=twat_genai.main)[1:])


def test_scripts_when_declared_then_match_the_verbs():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    verbs = {name.removeprefix("twat-genai-"): target for name, target in project["scripts"].items()}
    assert verbs.pop("twat-genai").endswith(":main")
    assert set(verbs) == set(cli.COMMANDS)
    assert all(callable(getattr(cli, target.partition(":")[2])) for target in verbs.values())


@pytest.mark.parametrize("args", [["--help"], ["generate", "--help"], ["backends"], ["models", "fal"]])
def test_cli_when_only_core_dependencies_then_works(args):
    code = (
        "import sys\n"
        "for name in ('PIL', 'fal_client', 'twat_os', 'openai', 'google', 'twat_image', 'twat_video', 'numpy'):\n"
        "    sys.modules[name] = None\n"
        "from twat_genai.backends.registry import BACKENDS, get_backend\n"
        "[get_backend(name) for name in BACKENDS]\n"
        "from twat_genai.__main__ import main\n"
        "main()\n"
    )
    done = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout + done.stderr


def test_import_when_package_loaded_then_no_backend_is():
    code = "import sys, twat_genai; print([m for m in sys.modules if m.startswith('twat_genai.backends.')])"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
    assert set(json.loads(done.stdout.replace("'", '"'))) == {
        "twat_genai.backends.base",
        "twat_genai.backends.registry",
    }
