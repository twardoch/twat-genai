---
this_file: README.md
---

# twat-genai

One interface to image and video generation backends, for the command line and for Python. Part of the [twat](https://github.com/twardoch/twat) framework.

Switching provider means changing one argument, not rewriting the call. A job you pay for is submitted once, never retried behind your back, and existing files are protected unless you allow overwriting.

## Install

```bash
uv pip install twat-genai          # all API backends, including fal text to image
uv pip install "twat-genai[fal]"   # plus fal uploads, upscaling and outpainting
uv pip install "twat-genai[all]"   # everything
```

Python 3.12 or newer. Set the key or sign in to the command-line tool for each provider you use. Install account tools separately and put them on your PATH.

| Backend | Operations | Key or executable |
| --- | --- | --- |
| `arliai` | `t2i` `i2i` | `ARLIAI_API_KEY` or `ARLIAI_API_TOKEN` |
| `chutes` | `t2i` `i2i` `t2v` `i2v` | `CHUTES_API_KEY` or `CHUTES_API_TOKEN` |
| `fal` | `t2i` `i2i` | `FAL_KEY` |
| `gemini` | `t2i` `i2i` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `modelslab` | `t2i` `i2i` | `MODELSLAB_API_KEY` |
| `openai` | `t2i` `i2i` | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` |
| `poe` | `i2v` | `POE_API_KEY` |
| `pollinations` | `t2i` `i2i` | `POLLINATIONS_API_KEY`, `POLLINATIONS_API_TOKEN` or `POLLINATIONS_ENTER_API_KEY` |
| `quotio-gpt` | `t2i` `i2i` | `QUOTIO_API_KEY` |
| `quotio-grok` | `t2i` `i2i` `t2v` `i2v` | `QUOTIO_API_KEY` |
| `quotio-nano` | `t2i` `i2i` | `QUOTIO_API_KEY` |
| `heygen` | `t2v` `i2v` | `mcx-heygen` |
| `higgsfield` | `t2i` `i2i` `t2v` `i2v` | `mcx-higgsfield` |
| `kling` | `t2i` `i2i` `t2v` `i2v` | `kling login` |
| `local` | `t2i` `i2i` | `uv` and the selected runtime |
| `magnific` | `t2i` `i2i` `t2v` `i2v` | `mcx-magnific` |
| `pika` | `t2i` `i2i` `t2v` `i2v` | `mcx-pika2` (plan credits) |
| `pika-api` | `t2i` `i2i` `t2v` `i2v` | `mcx-pika-api` (separate API billing) |
| `pixverse` | `t2i` `i2i` `t2v` `i2v` | `pixverse auth login` |
| `pollo` | `t2i` `i2i` `t2v` `i2v` | `mcx-pollo` |
| `pollo-cli` | `t2i` `i2i` `t2v` `i2v` | `pollo auth login` |
| `runway` | `t2i` `i2i` `t2v` `i2v` | `mcx-runway2` |
| `tobyflow` | `t2i` `i2i` | `mcx-tobyflow` with `TOBYFLOW_MCP_AUTH` or `TOBYFLOW_MCP_KEY` |

The operations are text to image, image to image, text to video and image to video.

All three Quotio backends use `TWAT_QUOTIO_BASE_URL`, which defaults to `http://127.0.0.1:8317/v1`. Set the key even when using the local proxy.

## Command line

```bash
twat-genai backends                     # what is available; add t2v to filter
twat-genai models fal                   # model names of one backend

twat-genai generate t2i --backend openai --prompt "a quiet forest" --params '{"size":"1024x1024","quality":"high"}'
twat-genai generate i2i --backend gemini --prompt "match the lighting" --images subject.png,light.png --params '{"relight":true}'
twat-genai generate i2i --backend openai --prompt "add a kite" --images sky.png --params '{"mask":"mask.png"}'
twat-genai generate i2v --backend chutes --prompt "waves" --images first.png,last.png --output clip.mp4
```

`generate` prints JSON with the saved `files`, the source `urls` and the provider's answer in `raw`.

| Option | Meaning |
| --- | --- |
| `--prompt`, `--prompt_file` | Text, a UTF-8 file, or both: the file comes first |
| `--images` | A path or URL; several as `a.png,b.png` or `'["URL1","URL2"]'` |
| `--model` | An ID or alias from `models`; the default depends on the backend |
| `--output` | A file or a directory; a path without a suffix is a directory |
| `--overwrite` | Allow replacing existing files, except local inputs |
| `--dry_run` | Show the payload without a key, upload or submission |
| `--verbose` | Log debug messages to stderr |
| `--params` | Backend parameters as one JSON object, e.g. `'{"seed":7,"quality":"high"}'` |

Use full option names. Unknown or repeated flags stop the command before submission. `--help` anywhere before `--` prints help without dispatching. Put backend options only in `--params`. Use JSON booleans such as `false` without quotes. Built-in boolean flags accept a bare flag for true, or `true` and `false` in any letter case. Python callers still pass backend options as keyword arguments.

Gemini's `relight` mode labels the first image as the subject and the second as the lighting reference. It defaults to Flash 3.1, `quality="4K"`, `aspect="9:16"` and `thinking="MINIMAL"`. Supply a prompt as usual. Python callers can use `RELIGHT_PROMPT` from `twat_genai.backends.gemini` for the portrait preset. OpenAI edits default to `gpt-image-1` and accept an optional `mask`.

ModelsLab and Pollinations upload local reference images to their media services. Use `--dry_run` to preview without uploading. Poe requires a non-empty motion prompt even with `enhance=true`. Image-only animation is unavailable. Enhancement calls a separate bot and can call a second bot if the first refuses or returns empty text.

Quotio Grok accepts one video per request (`n=1`). Make a separate paid call for each additional video. Generation waits 2.5 seconds before the first status check. A later `query` starts immediately.

A job that is still running comes back with a `job_id`. Look it up later:

```bash
twat-genai query fal t2i:fal-ai/flux-lora/REQUEST_ID --output results
twat-genai query modelslab i2i:12345 --output edited.png
twat-genai query quotio-grok t2v:REQUEST_ID --output clip.mp4
```

`query BACKEND JOB_ID [--output PATH] [--overwrite]` checks once and never submits. It saves finished media under the same rules as `generate`, defaulting to the current directory. The JSON includes `files`, any public `urls` and the `job_id` of any jobs still running. A polling outage during generation also returns a resumable ID. If a lookup fails, retry `query` with that ID.

After acceptance, status checks and result downloads can each fail up to five consecutive times, including HTTP 404. Pauses grow from 2 to 10 seconds. A successful read resets the count. If Grok returns an unfamiliar state, look for its name in `raw.status`.

An explicit output that points to an input stops generation before submission, even with `--overwrite`. This includes the prompt file, images and local files in nested options. If a generated name would replace an input, the result gets the next free name, such as `a-cat-2.png`.

URL downloads are limited to 100 MiB per input and 4 GiB per result. Each network read can wait up to 60 seconds. A download that keeps making progress has no overall time limit.

Ctrl-C reports known job IDs and the URLs of finished results still to save. Keep these links private. Signed URLs stay intact except for known API keys of at least eight characters.

## Local inference

Run `twat-genai models local` to list ten image generators. Each uses an isolated `uv run --script` environment. Start with `twat-genai local supra-onnx download`, then `twat-genai generate t2i --backend local --model supra-onnx --prompt "fog on the hills"`.

Generation never downloads. Set `TWAT_GENAI_MODELS` or `LMSTUDIO_MODELS` (in that order), or use the `models` folder in the platform’s `twat` user data directory. See [local inference](docs/local.md) for model variants, edits, setup and the two CLI-only tools, `mindview` and `qwen-pe`.

## Account commands

`backends` and `generate --dry_run` start no child process. A preview shows local arguments before uploads and live discovery. For example, Pika API previews a model endpoint and a provisional image field. `models` asks the signed-in account which models it offers.

```bash
twat-genai generate t2i --backend higgsfield --prompt "morning light" --params '{"wait":false}' --dry_run
twat-genai generate i2v --backend pixverse --images first.png,last.png --prompt "sunset" --params '{"mode":"transition"}' --dry_run
twat-genai query higgsfield 't2i:JOB_ID' --output results
```

Set `wait` to `false` in `--params` to return the ID after submission. By default the polling budget is 900 seconds. Set `timeout` in seconds to change it. Zero checks once. Keep the **entire** returned ID, including any operation, commas or query string. Quote it in the shell. If submission is interrupted, check the account before trying again.

Submission has a separate time limit. Use `"submit_timeout":1200` to raise it in seconds. The defaults are 300 seconds for Higgsfield and Pollo CLI, 1,800 for OpenCLI generation and 120 for other account tools. PixVerse allows its `timeout` plus 120 seconds (720 by default). A smaller `submit_timeout` leaves the provider limit in place.

Only a completed state permits a download. Unfamiliar states keep polling and appear in `raw.status` when the wait ends. A missing or unreadable status gets the same bounded retries as a transport failure, then returns the job ID and `raw.status` set to `unreadable`. A refusal without a job ID or completed item raises `BackendError` immediately.

Both `generate` and `query` save completed items even while others are running. Pass the **latest** returned `job_id` to `query` to avoid saving them again. A shared ID can include a `#saved=` suffix that tracks completed outputs. Python returns partial failures in `raw["failures"]` alongside saved files and any recovery ID. The CLI prints the result before exiting with status 1. Kling warns when it reports `partial_completed`.

- Pika can return a quote and request ID in `raw`. It never approves a quote automatically. For a custom Pollo MCP model, also pass `brand` in `--params`.
- For PixVerse `extend` or `upscale`, use `t2v` with `mode` and `video` in `--params`. A prompt is still required. If submission times out, the error includes the PixVerse key. To repeat that exact request deliberately, pass the same `"idempotency_key":"…"`.
- TobyFlow uses the online Chrome runner selected by `TOBYFLOW_RUNNER` or `runner`. Set `TOBYFLOW_DOWNLOADS` if Chrome saves outside Downloads. Flow generates at 2K. Its default 4K download and optional 8K download use `opencli vexy-flow` in the same signed-in project. Choose `"upscale_engine":"tf"` for TobyFlow browser delivery or `"download_resolution":"2k"` for the original size. To generate through OpenCLI, set `"engine":"oc"`. Only `"yes":true` passes its credit approval flag. Set `profile` to select the OpenCLI Chrome profile for generation or upscaling. The ID retains it for `query`. TobyFlow looks for matching job or item IDs first, then checks the timestamp and either the full prompt or its first 200 characters followed by `…`.

### Specialist MCP tools

```bash
twat-genai service heygen tools
twat-genai service heygen schema heygen--list-avatar-groups
twat-genai service heygen run heygen--list-voices --params '{}' --dry_run
```

**`run` can spend credits.** Copy the exact name from `tools`. A dry run only prints the command. A real run checks the live schema, calls the named tool once and prints its JSON response. `--params` accepts a JSON object or a UTF-8 JSON file. `--save_response PATH` saves the JSON to a new file.

Service names map directly to `mcx-SERVICE`. Choose `heygen`, `higgsfield`, `magnific`, `pika`, `pika2`, `pika-api`, `pollo`, `runway` or `runway2`. The generation backends use the `pika2` and `runway2` connections.

### Differences from the standalone scripts

- Use `service` for HeyGen avatars and voices, Pika apps and other listed MCP tools. Generation handles reference uploads and result downloads. The standalone file-transfer shortcuts are omitted because each provider has its own signing and delivery steps.
- Use `query` for a single status check or let `generate` wait. The native PixVerse and Pollo account, usage, history and detailed capability commands stay in their own CLIs. They manage the account or inspect native schemas outside the four generation operations. Pollo CLI `r2v` (`ref2video`) selects subject or style references, which the shared start-frame `i2v` operation cannot express.
- TobyFlow's `runners`, `results`, `fetch`, `credits`, `projects` and `upload` commands manage browser state or saved assets outside a generation job. They remain in the standalone script. Select the profile explicitly because automatic discovery would search other signed-in profiles. An `EXTENSION_BUSY` response does not trigger a repeat submission because acceptance may be uncertain.

## Python

```python
from twat_genai import BackendError, generate, query

try:
    result = generate("t2i", "a red panda", backend="fal", size="1024x768", output="out")
except BackendError as error:
    print(error)  # says what to fix, or lists the job IDs and URLs to recover
else:
    print(result.files)
    if result.job_id:
        print(query("fal", result.job_id, output="out"))
```

`list_backends(operation)` and `list_models(backend)` return plain dictionaries.

## fal

Every operation requires a non-empty prompt, including upscalers that ignore it. New fal job IDs include the operation. Older IDs still work, with `i2i` assumed for endpoints outside the catalogue.

Models are short names such as `flux-lora`, `flux-lora-depth`, `upscale-clarity` and `outpaint-bria`, or any full fal endpoint ID. These keys in `--params` control fal generation. Other keys go to the endpoint.

- Set `size` to `1024x768`, `16:9` or a fal preset such as `square_hd`. For outpainting this sets the target canvas.
- Set `lora` to a phrase from the LoRA library or `path[:scale]`. Separate several with `;`.
- With `"expand": true`, the prompt `"a {red,blue} car; a dog"` becomes three prompts. **Each is a paid job.**
- For `outpaint-bria`, `border` sets the seam width as a percentage of the short side. **Repainting the seam is a second paid job.**
- Set `"wait": false` to return a `job_id` immediately. Otherwise `timeout` limits the wait in seconds (900 by default).

```bash
twat-genai generate t2i --backend fal --prompt "a cat" --params '{"lora":"shou_xin; owner/style:0.8"}'
twat-genai generate i2i --backend fal --model outpaint-flux --images photo.png --params '{"size":"1536x1024"}' --prompt "a beach"
```

The LoRA library is a JSON file of `{"phrase": [{"url": "owner/model", "scale": 1.0}]}`. `TWAT_GENAI_LORA_LIB` points to your own; otherwise `loras.json` in the twat data folder is used, then the bundled one.

## Add a backend

1. Subclass `Backend` from `twat_genai.backends.base`; its docstring lists the rules.
2. Add one line to `BACKENDS` in `twat_genai/backends/registry.py`.
3. Use `backends/_io.py` for keys, images and output files. Pass a `Path` for a local result so `save_media` can stream a copy. Strings are URLs or data URIs.
4. Use `_http.submit_json` for paid JSON submissions. Use `_http.get_json(job=True, ...)` for accepted jobs. Pass `method="POST"` only for free, read-only checks. Other reads get at most three attempts.

```bash
uvx hatch test
uvx ruff check src tests && uvx ruff format --check src tests
```

## License

MIT
