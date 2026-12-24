<!-- this_file: AGENTS.md -->

# Working on twat-genai

One interface to image and video generation backends, part of the twat framework. This package is a plugin of [twat](https://github.com/twardoch/twat), registered
under the `twat.plugins` entry point as `genai`. It needs Python 3.12 or newer.

## Layout of `src/twat_genai/`

- `__main__.py`: The command line.
- `api.py`: The public entry points, used by the CLI, twat_image and twat_video.
- `backends/`: Inference backends. See `base` for the contract and `registry` for the table.
- `prompts.py`: Expand one prompt into several: `;` separates prompts, `{a,b}` lists alternatives.
- `service.py`: Specialist MCP tools outside the four generation operations.

## Rules

- A submitted job costs money. Never submit one, or start a provider's command-line tool, from a test or while exploring. Tests use fakes.
- `backends/_mcp_match.py`, `_mcp_jobs.py` and `_mcp_results.py` decide which reply belongs to which paid job. Two attempts to loosen the matching lost paid jobs. Change it only with a recorded reply and a failing test.
- After an uncertain submission, report the job ID and stop. Never submit again automatically.
- Error messages must not contain keys, signed links or account details. `_secrets.py` removes them.
- `twat-image` and `twat-video` rely on `api.py`.
- Results go to stdout, messages to stderr. Keep `--help` and imports offline.
- Use the shared launcher and `twat.common.files`. Never replace a file without `--overwrite`.
- Code and tests must work on Linux, macOS and Windows: name the encoding of text files, and compare paths as `Path` objects.
- Keep credentials, private paths and real provider calls out of code, tests and documentation.

## Check a change

```bash
uvx ruff check --no-fix src tests
uvx ruff format --check src tests
uvx hatch test
```

These are the checks that CI runs on Linux. The host repository's `windows.yml` workflow runs the tests of all
packages on Windows. To test against a host checkout, put its `src` first on `PYTHONPATH`. If Hatch reports
missing `twat` features, its environment is old: run `uvx hatch env prune`.

## Release

The version comes from the Git tag; `__version__.py` is generated. **Pushing a `vX.Y.Z` tag publishes to PyPI**, and
a published version cannot be replaced. Before tagging, move the `[Unreleased]` entries of `CHANGELOG.md` under
the new version. `uvx gitnextver` commits everything in the folder, tags the next patch version and pushes both.
