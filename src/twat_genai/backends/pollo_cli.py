# this_file: src/twat_genai/backends/pollo_cli.py
"""Pollo account CLI. Quote the exact generation before spending credits."""

from twat_genai.backends._io import is_local_media
from twat_genai.backends._mcp import CLIBackend, Data, run
from twat_genai.backends._mcp_results import selected
from twat_genai.backends._secrets import compact
from twat_genai.backends.base import BackendError, MediaRequest, Operation
from twat_genai.backends.pollo import check_credit

MODES = {"t2i": "text2image", "i2i": "image2image", "t2v": "text2video", "i2v": "image2video"}


class PolloCLIBackend(CLIBackend):
    name = "pollo-cli"
    completed_states = frozenset({"succeed", "completed", "succeeded"})
    submit_timeout = 300
    status_rows = "generations"
    status_field = "task_id"  # A generation ID in a reply names one output.
    exe = "pollo"

    def models(self) -> list[Data]:
        result = run([self.exe, "--json", "model", "list"], kind="listing")
        rows = compact(result.get("models") or result.get("items") or [])
        models = []
        for row in rows:
            if isinstance(row, str):
                models.append({"id": row})
            elif isinstance(row, dict):
                model = row.get("id") or row.get("alias") or row.get("model")
                if isinstance(model, str) and model:
                    if row.get("brand") and "/" not in model:
                        model = f"{row['brand']}/{model}"
                    models.append({**row, "id": model})
        return models

    def build(self, request: MediaRequest, params: Data) -> list[str]:
        mode = MODES[request.operation]
        kind = mode.split("2")[1]
        model = request.model or ("openai/gpt-image-2-5" if kind == "image" else "bytedance/seedance-2-5")
        outputs = params.pop("num_outputs", None)
        if outputs is not None and (type(outputs) is not int or outputs < 1):
            msg = "num_outputs must be a positive integer"
            raise BackendError(msg)
        params["prompt"] = request.prompt
        for source in request.images:
            is_local_media(source)
        if "imageTail" in params:
            is_local_media(str(params["imageTail"]))
        fields: Data = {}
        if not request.dry_run:
            data = run([self.exe, "--json", "model", "get", model, "--type", mode], kind="listing")
            for capability in data["capabilities"]:
                if capability.get("type") == mode:
                    fields = {field["name"]: field for field in selected(capability)["fields"]}
                    break
            if not fields:
                msg = f"{model} has no {mode} capability"
                raise BackendError(msg)
        if request.images:
            ref = next(
                (key for key in ("images", "image", "refs") if key in fields), "images" if kind == "image" else "image"
            )
            if fields and fields.get(ref, {}).get("type") != "array" and len(request.images) > 1:
                msg = f"{model} accepts only one {ref}"
                raise BackendError(msg)
            params[ref] = list(request.images)
        if fields and (unknown := params.keys() - fields.keys()):
            msg = f"Unknown fields: {sorted(unknown)}"
            raise BackendError(msg)
        for key, spec in fields.items():
            if key in params:
                selected(spec)
            if spec.get("required") and key not in params:
                msg = f"Missing required field: {key}"
                raise BackendError(msg)
            if key in params and spec.get("values") and params[key] not in spec["values"]:
                msg = f"{key} must be one of {spec['values']}"
                raise BackendError(msg)
        args = [model, "--type", kind]
        for key, value in params.items():
            for item in value if isinstance(value, list) else [value]:
                args.extend(["--" + key, str(item).lower() if isinstance(item, bool) else str(item)])
        if outputs is not None:
            args.extend(["--numOutputs", str(outputs)])
        if not request.dry_run:
            quote = run([self.exe, "--json", "generate", "cost", *args], kind="preparation", timeout=300)
            credit = run([self.exe, "--json", "account", "status"], kind="preparation")["credit"]
            check_credit(credit, quote)
        return [self.exe, "--json", "generate", "create", *args]

    def lookup(self, job: str, operation: Operation) -> Data:  # noqa: ARG002
        return run([self.exe, "--json", "generate", "get", job], kind="result")
