---
this_file: README.md
---

# twat-genai

One interface to image and video generation backends, for the command line and for Python. Part of the [twat](https://github.com/twardoch/twat) framework.

Switching provider means changing one argument, not rewriting the call. A job you pay for is submitted once, never retried behind your back, and its result never overwrites a file.

## Install

```bash
uv pip install twat-genai          # openai, gemini, chutes, and fal text to image
uv pip install "twat-genai[fal]"   # plus fal uploads, upscaling and outpainting
uv pip install "twat-genai[all]"   # everything
```

Python 3.12 or newer. Set the key of each provider you use:

| Backend | Operations | Key |
| --- | --- | --- |
| `chutes` | `t2i` `i2i` `t2v` `i2v` | `CHUTES_API_KEY` or `CHUTES_API_TOKEN` |
| `fal` | `t2i` `i2i` | `FAL_KEY` |
| `gemini` | `t2i` `i2i` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `openai` | `t2i` | `OPENAI_API_KEY`; optional `OPENAI_BASE_URL` |

The operations are text to image, image to image, text to video and image to video.

## Command line

```bash
twat-genai backends                     # what is available; add t2v to filter
twat-genai models fal                   # model names of one backend

twat-genai generate t2i --backend openai --prompt "a quiet forest" --size 1024x1024
twat-genai generate i2i --backend gemini --prompt "match the lighting" --images subject.png,light.png
twat-genai generate i2v --backend chutes --prompt "waves" --images first.png,last.png --output clip.mp4
```

`generate` prints JSON with the saved `files`, the source `urls` and the provider's answer in `raw`.

| Option | Meaning |
| --- | --- |
| `--prompt`, `--prompt_file` | Text, a UTF-8 file, or both: the file comes first |
| `--images` | A path or URL; several as `a.png,b.png` or `'["URL1","URL2"]'` |
| `--model` | An ID or alias from `models`; the default depends on the backend |
| `--output` | A file or a directory; a path without a suffix is a directory |
| `--overwrite` | Allow replacing existing files |
| `--dry_run` | Show the payload; needs no key and sends nothing |
| `--verbose` | Log debug messages to stderr |

Any other option goes to the backend, for example `--seed 7` or `--quality high`.

A job that is still running comes back with a `job_id`. Look it up later:

```bash
twat-genai query fal fal-ai/flux-lora/REQUEST_ID
```

`query` prints the result URLs and does not download them.

## Python

```python
from twat_genai import BackendError, generate, query

try:
    result = generate("t2i", "a red panda", backend="fal", size="1024x768", output="out")
except BackendError as error:
    print(error)  # says what to fix, or lists the job IDs and URLs to recover
else:
    print(result.files or query("fal", result.job_id).urls)
```

`list_backends(operation)` and `list_models(backend)` return plain dictionaries.

## fal

Models are short names such as `flux-lora`, `flux-lora-depth`, `upscale-clarity` and `outpaint-bria`, or any full fal endpoint ID. These options are handled here; the rest go to the endpoint:

- `--size`: `1024x768`, `16:9`, or a fal preset such as `square_hd`. When outpainting, the target canvas.
- `--lora`: a phrase from the LoRA library, or `path[:scale]`; separate several with `;`.
- `--expand`: turn `"a {red,blue} car; a dog"` into three prompts. **Each is a paid job.**
- `--border`: with `outpaint-bria`, the percentage of the short side to repaint along the seam. **This is a second paid job.**
- `--wait=False`, `--timeout`: return a `job_id` at once, or after that many seconds (900 by default).

```bash
twat-genai generate t2i --backend fal --prompt "a cat" --lora "shou_xin; owner/style:0.8"
twat-genai generate i2i --backend fal --model outpaint-flux --images photo.png --size 1536x1024 --prompt "a beach"
```

The LoRA library is a JSON file of `{"phrase": [{"url": "owner/model", "scale": 1.0}]}`. `TWAT_GENAI_LORA_LIB` points to your own; otherwise `loras.json` in the twat data folder is used, then the bundled one.

## Add a backend

1. Subclass `Backend` from `twat_genai.backends.base`; its docstring lists the rules.
2. Add one line to `BACKENDS` in `twat_genai/backends/registry.py`.
3. Use `backends/_io.py` for keys, images and output files, and `backends/_http.py` for requests.

```bash
uvx hatch test
uvx ruff check src tests && uvx ruff format --check src tests
```

## License

MIT
