# this_file: src/twat_genai/backends/_mcp_jobs.py
"""Poll account jobs without replaying submissions or discarding completed siblings."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp_results import Data, Status, batch_field, status
from twat_genai.backends._secrets import compact, redact
from twat_genai.backends.base import BackendError, MediaRequest, MediaResult, Operation

if TYPE_CHECKING:
    from twat_genai.backends._mcp import CLIBackend


def _states(backend: CLIBackend, reply: Data, job: str) -> list[Status]:
    classify = partial(status, completed=backend.completed_states, failed=backend.failed_states)
    parent = classify(reply)
    field = backend.status_rows or batch_field(parent.body)
    rows = parent.body.get(field) if field else None
    states = [parent]
    if isinstance(rows, list) and rows:
        states = [
            classify(row if isinstance(row, dict) else {})._replace(position=index) for index, row in enumerate(rows, 1)
        ]
        if not backend.status_rows:
            # A batch-level URL may be a preview. Pass only the confirmed rows.
            done = [s.body for s in states if s.outcome == "completed"]
            states = [s for s in states if s.outcome != "completed"]
            if done:
                word = parent.word if parent.outcome == "completed" else "completed"
                states.append(Status("completed", word, {"status": word, field: done}))
        if parent.outcome in ("failed", "running"):
            states.append(parent)
        if job and backend.batch_status and reply.get("allTerminal") and len(rows) != len(job.split(",")):
            states.append(Status("failed", "incomplete", {"received": len(rows)}))
    if reply.get("allTerminal") is False and not any(s.outcome == "running" for s in states):
        states.append(Status("running", "running", reply))
        states = [s for s in states if s.outcome != "unreadable"]
    return states


def _read(backend: CLIBackend, job: str, op: Operation) -> list[Status]:
    reply = backend.lookup(job, op)
    states = _states(backend, reply, job)
    if any(s.outcome == "unreadable" for s in states) and not any(s.outcome == "failed" for s in states):
        msg = f"Unreadable status for {job}: {compact(reply)}"
        raise _http.ReadError(msg)
    return states


def _wait(backend: CLIBackend, ids: list[str], op: Operation, timeout: float) -> dict[str, list[Status]]:
    answers: dict[str, list[Status]] = {}

    def check() -> bool | None:
        running = False
        for job in ids:
            if job in answers and all(s.outcome != "running" for s in answers[job]):
                continue
            try:
                states = _http.retry_read(partial(_read, backend, job, op))
            except _http.ReadError as exc:
                states = [Status("unreadable", "unreadable", {"error": str(exc)})]
            except BackendError as exc:
                states = [Status("failed", "error", {"error": str(exc)})]
            answers[job] = states
            running |= any(s.outcome == "running" for s in states)
        if running and not any(s.outcome == "unreadable" for states in answers.values() for s in states):
            return None
        return True

    _http.poll(check, timeout=timeout, interval=5)
    return answers


def collect(
    backend: CLIBackend, request: MediaRequest, token: str | None, ids: list[str], timeout: float | None, data: Data
) -> MediaResult:
    op = request.operation
    job_key = ",".join(ids)
    initial = _states(backend, data, job_key)
    if not token or any(s.outcome == "failed" for s in initial):
        answers = {job_key: initial}
    elif timeout is None:
        return MediaResult(backend.name, op, job_id=redact(token), raw=compact(data))
    else:
        answers = _wait(backend, [job_key] if backend.batch_status else ids, op, timeout)
    failures = backend._failures
    completed = []
    waiting = []
    for job, states in answers.items():
        for state in states:
            if state.outcome == "failed":
                part = f"item {state.position}" if state.position else "batch" if len(states) > 1 else "job"
                failures.append(f"{job} {part} failed: {compact(state.body)}")
            elif state.outcome == "completed":
                completed.append((job, state.position, state.body))
            else:
                waiting.append(state.word)
    if waiting and not failures:
        if not token:
            msg = f"Returned no job ID: {compact(data)}. {_http.MAYBE_ACCEPTED}"
            raise BackendError(msg)
        return MediaResult(backend.name, op, job_id=redact(token), raw=compact({**data, "status": ", ".join(waiting)}))

    items: list[str | Path] = []
    for job, index, body in completed:
        label = f"{job} item {index}" if index else job or backend.name
        try:
            found = backend.items(body, job, op)
            if not found:
                failures.append(f"No media for {label}: {compact(body)}")
            items.extend(found)
        except _http.ReadError as exc:
            if token and len(completed) == 1 and not failures:
                return MediaResult(
                    backend.name, op, job_id=redact(token), raw=compact({**data, "status": "unreadable"})
                )
            failures.append(f"{label}: {exc}")
        except BackendError as exc:
            failures.append(f"{label}: {exc}")

    files, urls = _io.save_media(items, request, job_id=token, failures=failures) if items else ((), ())
    if failures:
        if waiting:
            failures.append(f"Unfinished: {', '.join(waiting)}")
        if files:
            failures.append(f"Saved: {', '.join(map(str, files))}")
        raise BackendError("\n".join(failures))
    if not token:
        return MediaResult(backend.name, op, files, urls, raw=compact(data))
    jobs = {job: states[0].body if len(states) == 1 else [s.body for s in states] for job, states in answers.items()}
    return MediaResult(backend.name, op, files, urls, raw=compact({"jobs": jobs}))
