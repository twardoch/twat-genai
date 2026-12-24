---
this_file: CHANGELOG.md
---

# Changelog

All notable changes to the twat-genai project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.0.3] - 2026-12-24

### Documentation

- The code is the same as in the previous version.
- `AGENTS.md` describes the layout, rules, checks and release of this package.
- Finished and outdated entries are gone from the planning files.

## [3.0.2] - 2026-12-23

### Fixed

- On Windows, a paid result is saved under the next free name when a folder already has the generated name.
  Before, saving failed with "Permission denied". A dangling link with that name is now kept. Before, the
  result replaced it and left an empty file at the link's missing target.

## [3.0.1] - 2026-12-23

### Fixed

- Every job in an account batch now ends as exactly one of saved, failed or pending. One matching step compares provider IDs without local markers such as Kling's `clean:` or TobyFlow's `?runner_id=`, so a finished job is no longer reported as pending too.
- A submission reply that names its jobs in different ID fields keeps all of them. The reply stays in `raw["submission"]` after waiting.
- `generate` keeps waiting until the time limit for a job that a status reply leaves out. A finished job that comes back with a newly signed link no longer hides an unfinished one.
- Output that names a job nobody asked for is reported and never saved. The requested job stays pending.
- TobyFlow with `engine="oc"` saves the finished images when another image in the batch failed.
- When the result itself failed, the input image is no longer saved in its place.
- A refused upload, confirmation or quote stops a paid command even if the refusal is one word such as `upload-failed`, or spans several lines. Lists of tags or captions that contain words like "failed" no longer block a valid upload.
- Access tokens and email addresses in JSON error text are hidden in errors, `raw` and command output, including nested or cut-off JSON. Paging tokens and job IDs stay visible.
- A reply that names the requested job now owns everything inside it, whatever IDs its outputs carry. A finished reply such as `{"id": …, "status": "completed", "results": [{"id": …, "url": …}]}` is saved instead of polling its outputs as jobs.
- Magnific rows without an identifier may change places between status replies. Every job of the batch is asked about again until all have an answer, so no finished job is lost. Until then the returned ID names the whole batch, with marks for the saved files, so resuming downloads nothing twice. Rows with identifiers keep the shorter ID.
- A status reply that repeats itself as JSON text no longer leaves saved or failed jobs waiting until the time limit. Waiting also stops when the provider says that everything has ended.
- One failed row without an identifier no longer hides the jobs that are still running. The failure is reported and every job that may still run keeps its ID.
- A finished video is saved when only a side result, such as its thumbnail, failed.
- Refusals inside any list of an upload or quote reply, or attached to a link or file name, stop the paid command. Harmless values such as `no_error` or a bucket called `error-logs` do not.
- PixVerse replies that list several image IDs, and a query for a Kling job with and without its watermark, keep every job. A submitted job marked `uploaded` is tracked if it is the only one.
- Email addresses and tokens in plain error text, in lists and in JSON nested inside text are hidden too. So is a whole object or list under a private name, a cookie header, `--api-key VALUE`, `api_key="VALUE"` and `token=VALUE`.
- A nested row that names another job of the same query answers that job.
- Video jobs never save an image field as the result, unless the row is marked as a video or its link names a video file. A failed `video` field counts as a failed result.
- Two result links that differ only in `token` are two files. Resuming no longer skips the second one.

## [3.0.0]

One interface now covers every backend. The Python API, the CLI verbs and the package layout are new, and nothing from 2.x is kept for compatibility.

### Added

- The `local` backend runs ten image generators in isolated uv environments. Five support edits. `twat-genai local RUNNER ACTION` and `twat-genai-local` also expose model downloads, preparation, serving, Mindview and Qwen prompt rewriting. Runner exit codes reach the CLI.
- Local generation uses offline runtimes, reports the exact download command for missing weights and stages images before publication. Offline tests cover argument forwarding, output protection, script metadata and wheel contents.
- Account backends for Higgsfield, Kling, Magnific, HeyGen, Pika, Pollo, PixVerse, Runway and TobyFlow. Pika API has separate billing. Pollo also supports its native CLI.
- `service SERVICE tools|schema|run` and `twat-genai-service` expose specialist MCP tools. A real run checks the schema and invokes the exact named tool once. Dry runs skip discovery and uploads.
- When only part of an account job fails, the saved files are returned with `raw["failures"]` and the CLI exits with status 1. A batch keeps the ID of every job without a final answer. `service ... run` prints the reply, then exits with status 1 if the job failed.
- Email addresses in `email` fields, and credentials such as `accessToken`, are hidden in printed replies and errors. Paging tokens stay visible.
- Resumable account jobs retain their operation and retrieval settings. Polling timeouts return an ID for unfinished work. Download errors report the ID for recovery with `query`.
- `generate()`, `list_models()`, `query()`, `list_backends()` and `get_backend()`, with `MediaRequest`, `MediaResult` and `BackendError`. Importing the package loads no backend and no provider SDK.
- CLI verbs `generate OPERATION`, `backends`, `models BACKEND`, `query BACKEND JOB_ID` and `version`, each also a `twat-genai-VERB` script. Results are printed as JSON.
- `dry_run` for every backend: validates and shows the payload without a key, an upload or a submission.
- `gemini` supports text to image as well as editing. `chutes` reaches HiDream text to image.
- fal: any full endpoint ID works as `model`; `wait=False` returns a job ID for `query`.
- Seven lazily loaded API backends use the existing HTTP client. ArliAI, ModelsLab and Pollinations generate and edit images. Poe animates an image, with optional prompt enhancement. Quotio GPT, Nano and Grok share the configured proxy. Grok also generates video from text or an image.
- ModelsLab image jobs and Quotio Grok video jobs return an operation-prefixed ID when polling times out. Use `query` to check the job and save finished media.
- OpenAI supports multipart image edits with an optional mask. Gemini's new `relight` option labels the subject and lighting reference and applies the portrait settings only when requested.

### Changed

- Every entry point uses the twat 3.0.0 launcher. Numeric-looking text stays text. Use full flag names. Unknown or repeated options and invalid booleans exit with status 2. Help anywhere before the argument separator prevents dispatch.
- Shared output checks reject input aliases and dangling symlinks. Service JSON uses atomic publication. Paid media keeps its own staging and collision handling so a late name conflict does not require another download.
- `query` checks once and saves completed media, including data URIs, with the same `output` and `overwrite` options as `generate`. It defaults to the current directory. New fal job IDs include the operation. Legacy IDs remain readable.
- The CLI accepts backend options in a single `--params` JSON object. Unknown flags and invalid booleans stop generation before submission. Python retains `**params`.
- fal requires a non-empty prompt even when the endpoint ignores it, including upscalers.
- Local results can be copied from a `Path`. Remote input and result downloads retain their size limits and time out after 60 seconds without data. SVG results keep their extension. Downloads accept both `binary/octet-stream` and `application/octet-stream`.
- A paid job is submitted exactly once. Status checks and downloads after acceptance allow five consecutive failures with increasing pauses, including HTTP 404. Other reads get at most three attempts. If the answer to a submission is lost, the error says that the job may have been accepted.
- Existing files are never replaced without `overwrite`. An explicit output path is checked before submission; generated names move to the next free number. Downloads are written to a temporary file and renamed.
- Errors after submission include the job ID, the saved files and the result URLs.
- Prompt expansion (`;` and `{a,b}`) is opt-in with `expand=True`, because each expanded prompt is a paid job. Nested braces now expand correctly.
- Size, guidance, steps, strength, Gemini aspect ratio and Gemini thinking level are sent only when given; otherwise the provider's default applies. Before, Gemini always produced 9:16 at 4K.
- The seam repaint after a Bria outpaint is opt-in with `border`, because it is a second paid job.
- Python 3.12 or newer is required. `fal-client`, Pillow and `twat-os` moved to the `fal` extra.
- `openai` reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` only. It could previously send an OpenAI key to a `CLIPROXY_API_ENDPOINT` server.

### Fixed

- Account commands read their stdin payload from a temporary file. On Python 3.12, a slow-starting client now receives the full image request even after a two-second shutdown check.
- Failed uploads, confirmations, imports, quotes and account checks stop generation before it can spend credits. A failed tool, model, capability or runner blocks only requests that use it. PixVerse lists the other models even when a catalogue entry has failed.
- Account commands and `service run` retain accepted job IDs and completed results when another part of the reply is malformed or reports a failure. A refusal with neither raises immediately with the provider's reason.
- Account generation and `query` save finished items while others are running. Resume with the latest returned ID to avoid saving them again. Python reports partial failures in `raw["failures"]`. The CLI prints the result before exiting with status 1.
- Bonsai MLX and Qwen GGUF and MLX protect prompt enhancer weights from overwrites. When run directly, they derive the default filename from the original prompt before enhancement.
- Local dry runs reject unknown runner options, invalid types and unsupported choices. Lens MLX accepts only 3, 4, 5, 6 or 8 for `quantize`. Both local entry points forward arguments after `--` literally, including `--help`.

- Polling now shares one deadline across waits, retries, connections, response bodies and account commands. A timeout returns the job ID for later collection. Grok's initial wait counts towards the timeout.
- HTTP retries skip intermediate error bodies. Final diagnostics use at most 4 KiB within the remaining time and omit compressed streams.
- ModelsLab keeps the last reported message and ETA through successful fetches and save errors. Oversized ETAs use the default polling interval.

- Both Pollo clients check each generation. Only confirmed successes supply media. Unknown states remain visible in `raw.status` and unreadable replies use the bounded read policy.
- Kling warns on partial completion. TobyFlow matches saved job and item IDs first, then recent full or provider-shortened prompts. Its `profile` option persists for OpenCLI retrieval.
- Account tools run unbuffered. A complete answer survives a hung shutdown, and an interrupted submission warns about possible acceptance. Restored provider submission limits can be raised with `submit_timeout`. PixVerse recognises `image_id` and reports a reusable `idempotency_key` for uncertain submissions.
- HeyGen accepts JSON surrounded by client messages and rejects missing media paths. Missing-ID errors retain text evidence. Reference validation precedes uploads. Upload failures and `service` file conflicts give appropriate recovery advice. Credentials with a scheme are redacted in both header and bare-token form.
- The README lists specialist commands available through `service` and omissions from the standalone scripts, including TobyFlow browser management, automatic profile search, busy retries and Pollo CLI `ref2video`.

- ModelsLab retains job IDs, status and provider messages, recognises queued and pending submissions, reports catalogue errors and uses a browser user agent for result downloads.
- Grok waits 2.5 seconds before polling a new video, including the single check with `timeout=0`. It reports terminal failures and preserves unknown states. Query filenames distinguish jobs even when their IDs produce the same slug. Each video needs a separate paid call (`n=1`).
- ArliAI tries its fallback catalogue after read errors except authentication failures. Poe requires a motion prompt and can use its second enhancer after an empty answer or HTTP 429.
- Grok and known fal endpoints reject incompatible operations. Quotio Nano rejects unsupported options, Gemini relighting resolves `nano`, and OpenAI omits unset fields.

- Authenticated reads drop caller headers on every redirect. Read-only POST polls can retry but cannot redirect. Keys of at least eight characters are redacted from errors, logs, dry runs and results. Long recovery URLs stay intact apart from the key itself. Downloads and redirects are refused when a credential, path segment or query value in the URL matches a registered key.
- Pollinations generation uses a single GET, with no redirects or retries. The test suite blocks unmocked child processes, including Python launches, and checks core-only CLI imports in-process.
- Temporary polling outages return resumable IDs. Ctrl-C reports known job IDs and finished, unsaved URLs, including the original fal outpaint during a seam repaint. Seam warnings preserve uncertain submission outcomes, and unreadable paid answers retain redacted evidence.
- Explicit outputs that alias images, prompt files or local files in nested options are refused before submission. A finished result gets a free numbered name if it would replace an input or its own local source, even with overwrite enabled.
- Results that arrived as base64 (OpenAI), `inlineData` (Gemini) or raw bytes (Chutes) were discarded after being paid for.
- fal image sizes were sent in fields that the FLUX endpoints do not have, and were ignored.
- fal submissions no longer go through the SDK, which repeats a failed POST up to ten times.
- The Gemini key is sent as a header instead of in the URL, where error messages could show it.
- LoRA URLs with a scale (`https://…:0.8`) were cut at the first colon, and trigger phrases were repeated once per LoRA file.

### Removed

- The verbs `image`, `video`, `list-providers` and `list-models`, the `TwatGenAiCLI` class, the `engines` and `core` packages, `ProviderName`, the per-medium request classes, the provider client classes and the unused Midjourney prompt parser.
- fal models `canny`, `drct` and `ccsr`, whose endpoints fal no longer publishes. The Recraft upscalers moved to fal's current endpoints.
- The `filename_prefix`, `filename_suffix` and output subdirectory options. Choose a file or directory with `output`.
- The `*_metadata.json` files next to fal images. fal generation now includes `job_ids`, `endpoint` and the compacted submitted `payload` alongside provider results in `MediaResult.raw`.
- Implicit `.env` loading. Export the keys, or run `uv run --env-file .env twat-genai …`.
- Direct dependency on `fire` and dependencies `twat-image`, `twat-fs`, `numpy`, `pydantic`, `requests`, `tqdm`, `rich`, `webcolors` and `dotenv`.

## Before 3.0.0

### Added

- `STYLE_GUIDE.md`: developer and user reference explaining all providers (FAL, Chutes, OpenAI, Gemini), operations, LoRA syntax, prompt syntax, and code conventions for non-AI-experts and contributors.
- `.github/workflows/ci.yml`: GitHub Actions CI running pytest across Python 3.10–3.12 plus ruff lint/format checks.

### Fixed

- `cli.py` `parse_image_size`: detect `NxM` format (e.g. `100x200`) and raise a targeted `"For custom image sizes use 'width,height'…"` error instead of the generic unknown-preset message.
- `engines/fal/client.py` outpaint error message: `{e!r}` → `{e}` so the message contains the readable error text rather than the `repr()` form.
- `engines/fal/client.py` `_process_generic`: moved `build_lora_arguments` call inside the `try` block so LoRA resolution errors are wrapped in `RuntimeError("Processing {model} job failed: …")`.
- Tests (`tests/test_fal_client.py`): fixed disconnected `mock_submit_job` and `mock_build_lora_arguments` fixtures that caused patches to be silently ignored; corrected stale assertions for TTI, I2I, and outpaint job parameters; fixed `num_outputs` → `num_images` key in outpaint assertions.
- Tests (`tests/test_cli.py`): made `test_cli_text_basic` synchronous (avoids nesting `asyncio.run()` inside pytest-asyncio's event loop); rewrote `test_cli_text_with_options` to use `TwatGenAiCLI` class directly.
- Tests (`tests/test_image_utils.py`): replaced plain `async def` mock functions with `AsyncMock`; fixed undefined variable references in download tests.

### Changed

- Full test suite green: **70 tests pass**, 0 failures, 0 errors (all network calls mocked for offline execution).

## [v1.7.5] - 2025-02-15

### Changed

- Improved error message formatting across the codebase
- Updated type hints to use modern Python syntax (e.g., `list[str]` instead of `List[str]`)
- Simplified union type hints using `|` operator (e.g., `str | None` instead of `Optional[str]`)

### Fixed

- Fixed circular imports in FAL engine modules
- Improved error handling and messaging in LoRA processing

## [v1.7.3] - 2025-02-15

### Added

- New FAL-specific image input handling
- Added `FALImageInput` class for better FAL API integration

### Changed

- Refactored image input processing for better type safety
- Updated dependency requirements for better compatibility

## [v1.6.2] - 2025-02-06

### Changed

- Updated dependency versions:
  - `twat>=1.0.0`
  - `twat-image>=1.0.0`

### Fixed

- Package dependency issues

## [v1.6.1] - 2025-02-06

### Changed

- Reorganized module exports in `__init__.py`
- Improved code organization and imports
- Enhanced type annotations throughout the codebase

### Fixed

- Various import and circular dependency issues
- Code style and formatting improvements

## [v1.6.0] - 2025-02-06

### Added

- Initial public release with core functionality
- Support for text-to-image generation
- Support for image-to-image transformation
- LoRA integration with FAL.ai
- Command-line interface
- Python API
- Configuration management
- Image processing utilities

### Features

- Multiple model support through FAL.ai
- Flexible prompt expansion system
- LoRA configuration management
- Image size presets and custom sizes
- Output directory management
- File naming conventions
- Environment variable configuration

## [v1.0.0] - 2025-02-06

### Added

- Initial project structure
- Basic package setup
- Core dependencies
- Development environment configuration

[v1.0.0]: https://github.com/twardoch/twat-genai/releases/tag/v1.0.0
[v1.6.0]: https://github.com/twardoch/twat-genai/compare/v1.0.0...v1.6.0
[v1.6.1]: https://github.com/twardoch/twat-genai/compare/v1.6.0...v1.6.1
[v1.6.2]: https://github.com/twardoch/twat-genai/compare/v1.6.1...v1.6.2
[v1.7.3]: https://github.com/twardoch/twat-genai/compare/v1.6.2...v1.7.3
[v1.7.5]: https://github.com/twardoch/twat-genai/compare/v1.7.3...v1.7.5
