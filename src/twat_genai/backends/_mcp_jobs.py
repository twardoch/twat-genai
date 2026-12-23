# this_file: src/twat_genai/backends/_mcp_jobs.py
"""Poll account jobs without replaying submissions or discarding completed siblings."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp_results import Data, Status, job_ids, states_of
from twat_genai.backends._secrets import compact, redact
from twat_genai.backends.base import BackendError, MediaRequest, MediaResult, Operation

if TYPE_CHECKING:
    from twat_genai.backends._mcp import CLIBackend


def _states(backend: CLIBackend, reply: Data, job: str) -> list[Status]:
    states = [
        state
        for layer in reply.get("reports", [reply])
        for state in states_of(layer, backend.completed_states, backend.status_rows)
    ]
    rows = [s for s in states if s.position]
    if backend.batch_status and rows and reply.get("allTerminal") and len(rows) != len(job.split(",")):
        states.append(Status("failed", "incomplete", {"received": len(rows)}))
    if reply.get("allTerminal") is False and not any(s.outcome == "running" for s in states):
        states.append(Status("running", "running", reply))
        states = [s for s in states if s.outcome != "unreadable"]
    if reply.get("command_error"):
        states.append(Status("failed", "error", {"error": reply["command_error"]}))
    return states


def _read(backend: CLIBackend, job: str, op: Operation) -> list[Status]:
    reply = backend.lookup(job, op)
    states = _states(backend, reply, job)
    if all(s.outcome == "unreadable" for s in states):
        msg = f"Unreadable status for {job}: {compact(reply)}"
        raise _http.ReadError(msg)
    return states


def _wait(backend: CLIBackend, ids: list[str], op: Operation, timeout: float) -> dict[str, list[Status]]:
    answers: dict[str, list[Status]] = {}

    def check() -> bool | None:
        for job in ids:
            previous = answers.get(job, [])
            if previous and all(s.outcome != "running" for s in previous):
                continue
            try:
                states = _http.retry_read(partial(_read, backend, job, op))
            except _http.ReadError as exc:
                states = [Status("unreadable", "unreadable", {"error": str(exc)})]
            except BackendError as exc:
                states = [Status("failed", "error", {"error": str(exc)})]
            answers[job] = states + [s for s in previous if s.outcome == "completed" and s not in states]
        outcomes = {s.outcome for states in answers.values() for s in states}
        return None if "running" in outcomes and not outcomes.intersection({"failed", "unreadable"}) else True

    _http.poll(check, timeout=timeout, interval=5)
    return answers


def _unfinished(job: str, states: list[Status]) -> list[str]:
    """Narrow a batch only when its rows identify the finished jobs."""
    parts = job.split(",")
    rows = [s for s in states if s.position]
    if len(parts) == 1 or len(rows) != len(parts):
        return parts
    done = {
        next((candidate for candidate in job_ids(row.body) if candidate in parts), key)
        for key, row in zip(parts, rows, strict=True)
        if row.outcome == "completed"
    }
    return [key for key in parts if key not in done] or parts


def collect(
    backend: CLIBackend, request: MediaRequest, token: str | None, ids: list[str], timeout: float | None, data: Data
) -> MediaResult:
    op = request.operation
    job_key, _, markers = ",".join(ids).partition("#saved=")
    ids = job_key.split(",") if job_key else []
    initial = _states(backend, data, job_key)
    use_initial = not token or timeout is None or any(s.outcome in ("failed", "completed") for s in initial)
    if use_initial:
        answers = {job_key: initial}
    else:
        answers = _wait(backend, [job_key] if backend.batch_status else ids, op, timeout)
        jobs = {
            job: states[0].body if len(states) == 1 else [s.body for s in states] for job, states in answers.items()
        }
        data = {"jobs": jobs}

    failures = backend._failures
    saved = set(markers.split(".")) if markers else set()
    files_to_save: list[str | Path] = []
    waiting = []
    pending = []
    for job, states in answers.items():
        fresh: dict[str, str | Path] = {}
        resume = use_initial and bool(token)
        for state in states:
            label = f"{job} item {state.position}" if state.position else job or backend.name
            if state.outcome == "failed":
                failures.append(f"{label} failed: {compact(state.body)}")
                continue
            if state.outcome != "completed":
                resume = True
                if state.outcome == "running" or not use_initial:
                    waiting.append(state.word)
                continue
            try:
                items = backend.items(state.body, job, op)
                if not items:
                    failures.append(f"No media for {label}: {compact(state.body)}")
                for item in items:
                    identity = state.body.get("id") or state.body.get("identifier")
                    key = f"{job}/{identity}" if identity and len(items) == 1 else str(item)
                    fresh[hashlib.sha256(key.encode()).hexdigest()] = item
            except _http.ReadError:
                resume = True
                waiting.append("unreadable")
            except (BackendError, ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as exc:
                failures.append(f"{label}: {exc}")
        files_to_save.extend(item for key, item in fresh.items() if key not in saved)
        if resume and job:
            parts = _unfinished(job, states) if backend.batch_status else [job]
            pending.extend(parts)
            if job == ",".join(parts):
                saved.update(fresh)

    if not token and not files_to_save and not failures:
        msg = f"Returned no job ID: {compact(data)}. {_http.MAYBE_ACCEPTED}"
        raise BackendError(msg)
    if waiting:
        data["status"] = ", ".join(waiting)
    items = list(dict.fromkeys(files_to_save))
    files, urls = _io.save_media(items, request, job_id=token, failures=failures) if items else ((), ())
    if failures:
        if len(files) != len(items) or not (files or pending):
            if files:
                failures.append(f"Saved: {', '.join(map(str, files))}")
            raise BackendError("\n".join(failures))
        data["failures"] = [f"Job {token or backend.name}: {failure}" for failure in failures]
    remaining = ",".join(pending)
    # A single handle may return cumulative rows. Never put signed URLs in a token.
    if remaining and saved:
        remaining += "#saved=" + ".".join(sorted(saved))
    next_id = redact(f"{op}:{remaining}") if remaining else None
    return MediaResult(backend.name, op, files, urls, job_id=next_id, raw=compact(data))
