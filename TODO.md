---
this_file: TODO.md
---

# Open work

- [ ] Add the remaining local backends for 3.0.0.
- [ ] Confirm with a paid run that the Chutes SkyReels, WAN, HiDream and rembg endpoints still answer; they are community chutes and can disappear.
- [ ] Confirm the current Gemini image model IDs behind the `nano`, `flash31`, `pro3` and `flash25` aliases.

## Testing against the host checkout

From this plugin directory, run `PYTHONPATH="$PWD/../../../src" uvx hatch test` with the local twat 3.0.0 wheel available to Hatch. For an existing environment with the test dependencies, use `PYTHONPATH="$PWD/src:$PWD/../../../src" python -m pytest`.
