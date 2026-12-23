---
this_file: docs/local.md
---

# Local inference

Choose a runner with `--model` (default `qwen-gguf`). Each runs in its own `uv run --script` environment. Run `download` first to install its dependencies and weights. Generation runs offline. Model storage uses `TWAT_GENAI_MODELS`, then `LMSTUDIO_MODELS`, then `models` under the platform’s `twat` user data directory.

```bash
twat-genai models local
twat-genai local supra-onnx download
twat-genai generate t2i --backend local --model supra-onnx --prompt "fog on the hills" --output hills.png
twat-genai local qwen-gguf models
twat-genai local qwen-gguf download --model uc-q4_k_m
twat-genai generate i2i --backend local --model qwen-gguf:uc-q4_k_m --images hills.png --prompt "add snow" --params '{"seed":7}'
```

All ten generators accept `t2i`. For `i2i`, supply one local image to `bonsai-gguf`, `bonsai-mlx`, `qwen-gguf`, `qwen-mlx` or `qwen-funacc`. Both Bonsai runners and Qwen GGUF accept `RUNNER:VARIANT`. The remaining generators are `anima-gguf`, `infinity-gguf`, `lens-mlx`, `supra-onnx` and `zimage-ios`.

- Set `SD_CLI` or install `sd-cli` on PATH for Bonsai GGUF, Qwen GGUF and Z-Image. MLX runners need Apple Silicon.
- After downloading Anima, Infinity or Qwen Fun-Acc, run `twat-genai local RUNNER prepare`. For Anima, also start `twat-genai local anima-gguf serve` in another terminal.
- Two tools run only through `local`. Mindview needs `download`, `prepare` and `serve` in order, plus Git and pnpm. For Qwen prompt rewriting, run `twat-genai local qwen-pe download --mode t2i` (or `i2i`) before using `"enhance":true` with Qwen GGUF or MLX.

`twat-genai-local RUNNER ACTION` also forwards runner arguments and returns the runner’s exit status.

Use `generate --dry_run` to check option names, value types and choices and preview the command without starting a process. The runner checks its remaining numeric limits, such as image size multiples and model-specific step ranges, when you generate the image.
