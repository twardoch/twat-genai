# this_file: src/twat_genai/backends/_mcp_jobs.py
"""Poll account jobs without replaying submissions or discarding completed siblings.

Every requested job ends as exactly one of saved, failed or pending. Pending means that the returned
token names it. A submission reply is final only for jobs with saved media; other jobs stay pending.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from twat_genai.backends import _http, _io
from twat_genai.backends._mcp_match import Match, match
from twat_genai.backends._mcp_results import (
    GENERIC,
    HANDLES,
    Data,
    Status,
    field_ids,
    media,
    result_failed,
    running_rows,
    states_of,
    without_images,
)
from twat_genai.backends._secrets import compact, redact, redact_reply
from twat_genai.backends.base import BackendError, MediaRequest, MediaResult, Operation

if TYPE_CHECKING:
    from twat_genai.backends._mcp import CLIBackend


def _states(backend: CLIBackend, reply: Data) -> list[Status]:
    states = [
        state
        for layer in reply.get("reports", [reply])
        for state in states_of(layer, backend.completed_states, backend.status_rows)
    ]
    if reply.get("command_error"):
        states.append(Status("failed", "error", {"error": reply["command_error"]}))
    return states


def _match(backend: CLIBackend, asked: list[str], requested: list[str], reply: Data, states: list[Status]) -> Match:
    """Name the lookup and the row in each state, then match the reply to jobs."""
    name = ",".join(asked)
    found = match(
        asked,
        reply,
        states,
        requested=requested,
        plain=backend.plain_id,
        id_field=getattr(backend, "status_field", ""),
        batch=backend.batch_status,
    )

    def label(states: list[Status]) -> list[Status]:
        return [s._replace(label=f"{name} item {s.position}" if s.position else name or backend.name) for s in states]

    own = {job: label(answers) for job, answers in found.own.items()}
    return found._replace(own=own, loose=label(found.loose), others=label(found.others))


def _read(backend: CLIBackend, job: str, op: Operation) -> tuple[Data, list[Status]]:
    reply = backend.lookup(job, op)
    states = _states(backend, reply)
    if reply.get("allTerminal") is False or (backend.status_rows and reply.get(backend.status_rows) == []):
        # Jobs without an answer are still running.
        return reply, [s for s in states if s.outcome != "unreadable"]
    if all(s.outcome == "unreadable" for s in states):
        msg = f"Unreadable status for {job}: {compact(reply)}"
        raise _http.ReadError(msg)
    return reply, states


def _running(states: list[Status]) -> bool:
    """A job that no reply has mentioned still counts as running."""
    return not states or any(s.outcome == "running" for s in states)


def _result(state: Status, op: Operation) -> Data:
    return without_images(state.body) if op.endswith("v") else state.body


def _unfinished(job: str, states: list[Status], plain: Callable[[str], str] = str, op: Operation = "t2i") -> list[str]:
    """Jobs in a submission reply that need a status lookup, because media has not arrived."""
    jobs = job.split(",")
    own = match(jobs, {}, states, plain=plain).own
    return [
        k
        for k in jobs
        if _running(own[k]) or not any(s.outcome == "completed" and media(_result(s, op)) for s in own[k])
    ]


def _identity(state: Status) -> str:
    return str(state.body.get("id") or state.body.get("identifier") or "")


def _name(state: Status) -> str:
    """Tell rows for other jobs apart, however often polls repeat them."""
    return next(iter(field_ids(state.body, (*HANDLES, *GENERIC))), str(state.body))


def _links(state: Status) -> list[str]:
    return [url.partition("?")[0] for url in media(state.body)]


def _merge(new: list[Status], old: list[Status]) -> list[Status]:
    """Keep finished outputs that a later reply leaves out. A link that was signed again is the same output."""

    def same(a: Status, b: Status) -> bool:
        if _identity(a) or _identity(b):
            return _identity(a) == _identity(b)
        return a.position == b.position and _links(a) == _links(b)

    finished = [s for s in new if s.outcome == "completed"]
    return new + [s for s in old if s.outcome == "completed" and not any(same(s, n) for n in finished)]


def _wait(backend: CLIBackend, ids: list[str], op: Operation, timeout: float, seed: Match) -> Match:
    """Ask only about unfinished jobs until each has an answer, one fails or the time is up.

    After a match by position ask about all those jobs again: the rows may change places.
    """
    own, loose, guessed, unmatched = dict(seed.own), seed.loose, set(seed.guessed), False
    others = {_name(s): s for s in seed.others}

    def check() -> bool | None:
        nonlocal loose, unmatched
        waiting = [job for job in ids if job in guessed or _running(own[job])]
        for asked in [waiting] if backend.batch_status else [[job] for job in waiting]:
            try:
                reply, states = _http.retry_read(partial(_read, backend, ",".join(asked), op))
            except _http.ReadError as exc:
                reply, states = {}, [Status("unreadable", "unreadable", {"error": str(exc)})]
            except BackendError as exc:
                reply, states = {}, [Status("failed", "error", {"error": str(exc)})]
            found = _match(backend, asked, ids, reply, states)
            for job, answers in found.own.items():
                if answers and job in guessed:
                    own[job] = answers  # The earlier row may have been another job's.
                elif answers and _running(own[job]):
                    own[job] = _merge(answers, own[job])
                else:
                    continue
                (guessed.add if job in found.guessed else guessed.discard)(job)
            loose = _merge(found.loose, loose)
            finished = [s for s in found.loose if s.outcome == "completed"]
            unmatched = reply.get("allTerminal") is True and len(finished) >= len(asked)
            others.update({_name(s): s for s in found.others})
        outcomes = {s.outcome for states in (*own.values(), loose) for s in states}
        return (
            None
            if any(map(_running, own.values())) and not (unmatched or outcomes & {"failed", "unreadable"})
            else True
        )

    _http.poll(check, timeout=timeout, interval=5)
    ours = {link for states in own.values() for s in states for link in _links(s)}
    loose = [s for s in loose if s.outcome == "failed" or not ours.intersection(_links(s))]
    if not any(map(_running, own.values())):
        # Every job has its own answer, so finished media beyond those is not ours.
        others.update({_name(s): s for s in loose if s.outcome == "completed"})
        loose = [s for s in loose if s.outcome == "failed"]
    return Match(own, loose, list(others.values()), guessed=frozenset(guessed))


# These change whenever a link is signed again. Any other part of the query may name the file.
SIGNING = re.compile(r"sig|signature|exp|expires|policy|hmac|s[eprtv]|key-pair-id|x-\w+-[\w-]+|\w*accesskeyid", re.I)


def _unsigned(link: str, *, bare: bool = True) -> str:
    """Leave out what signing changes. Without ``bare``, also leave out query parts that have no value."""
    link, _, query = link.partition("?")
    kept = [part for part in query.split("&") if part and not SIGNING.fullmatch(part.partition("=")[0])]
    query = "&".join(part for part in kept if bare or "=" in part)
    return f"{link}?{query}" if query else link


def _mark(state: Status, item: str | Path) -> str:
    """Identify an output without its job, because a row matched by position may belong to another one."""
    return _digest(f"{state.body.get('id') or ''}/{_unsigned(str(item))}")


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Outputs(NamedTuple):
    items: dict[str, str | Path]  # by a hash that stays the same when a link is signed again
    words: list[str]  # why the job is still open
    open: bool
    empty: bool  # finished, but without media
    marks: dict[str, str]  # by the same hash: another one that does not depend on the job


def _outputs(backend: CLIBackend, job: str, states: list[Status], op: Operation, *, submission: bool) -> Outputs:
    """Fetch one job's finished outputs and report its failures."""
    items: dict[str, str | Path] = {}
    marks: dict[str, str] = {}
    words = [] if states or submission else ["missing"]
    still_open, empty = not states, False
    failures = backend._failures
    for state in states:
        if state.outcome == "failed":
            failures.append(f"{state.label} failed: {compact(state.body)}")
        elif state.outcome != "completed":
            still_open = True
            if state.outcome == "running" or not submission:
                words.append(state.word)
        else:
            try:
                found = backend.items(_result(state, op), job, op)
            except _http.ReadError:
                still_open = True
                words.append("unreadable")
                continue
            except (BackendError, ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as exc:
                still_open = still_open or submission
                failures.append(f"{state.label}: {exc}")
                continue
            if not found:
                failures.append(f"No media for {state.label}: {compact(state.body)}")
                if not result_failed(state.body):
                    still_open = empty = True
            for item in found:
                identity = _identity(state)
                if identity == backend.plain_id(job) and isinstance(item, str):
                    identity = _unsigned(item, bare=False)  # The job's own ID does not tell its outputs apart.
                key = f"{job}/{identity}" if identity and len(found) == 1 else str(item)
                if items.get(_digest(key), item) != item:
                    key = str(item)  # Two rows share an ID, so it does not name one output.
                items[_digest(key)] = item
                marks[_digest(key)] = _mark(state, item)
    return Outputs(items, words, still_open, empty, marks)


def collect(
    backend: CLIBackend, request: MediaRequest, token: str | None, ids: list[str], timeout: float | None, data: Data
) -> MediaResult:
    op = request.operation
    job_key, _, markers = ",".join(ids).partition("#saved=")
    ids = job_key.split(",") if job_key else []
    initial = [*_states(backend, data), *(running_rows(data) if ids else [])]
    found = _match(backend, ids, ids, data, initial)
    outcomes = {s.outcome for states in (*found.own.values(), found.loose) for s in states}
    # Rows for other jobs, or media in a separate report that names no job, do not prove a final result.
    strangers = any(s.outcome != "failed" for s in found.others)
    unclear = {job for job in found.own if strangers or ("reports" in data and job in found.unnamed)}
    submission = (
        not ids
        or timeout is None
        or "failed" in outcomes
        or (strangers and "completed" in outcomes)
        or any(s.outcome == "completed" for job in unclear for s in found.own[job])
        or not _unfinished(job_key, initial, backend.plain_id, op)
    )
    if not submission and timeout is not None:
        # A finished job without media needs a lookup like any other.
        ready = {
            job: [s for s in own if s.outcome == "running" or (s.outcome == "completed" and media(_result(s, op)))]
            for job, own in found.own.items()
        }
        found = _wait(backend, ids, op, timeout, found._replace(own=ready))
        bodies = {job: [s.body for s in own] for job, own in found.own.items() if own}
        jobs = {job: rows[0] if len(rows) == 1 else rows for job, rows in bodies.items()}
        data = {**({"submission": data} if data else {}), "jobs": jobs}

    failures = backend._failures
    failures.extend(
        f"{s.label} {'failed' if s.outcome == 'failed' else 'matches no requested job, not saved'}: {compact(s.body)}"
        for s in found.others
    )
    saved = set(markers.split(".")) if markers else set()
    results = {job: _outputs(backend, job, own, op, submission=submission) for job, own in found.own.items()}
    if found.loose:
        results[""] = _outputs(backend, "", found.loose, op, submission=submission)
    # If two outputs of this reply share a mark, only the full link tells them apart.
    marked: dict[str, set[str]] = {}
    for r in results.values():
        for key, mark in r.marks.items():
            marked.setdefault(mark, set()).add(str(r.items[key]))
    for r in results.values():
        r.marks.update({key: _digest(str(r.items[key])) for key, mark in r.marks.items() if len(marked[mark]) > 1})
    # Rows matched by position may have changed places, so until all have ended any of these jobs may still run.
    ended = ("completed", "failed")
    unsure = found.guessed if any(s.outcome not in ended for j in found.guessed for s in found.own[j]) else frozenset()
    pending = [
        job
        for job, r in results.items()
        if job and (r.open or job in unsure or (submission and (job in unclear or not r.items)))
    ]
    empty = {job for job, r in results.items() if r.empty}
    waiting = list(dict.fromkeys(word for r in results.values() for word in r.words))
    files_to_save = [item for r in results.values() for key, item in r.items.items() if not saved & {key, r.marks[key]}]
    # A pending job may repeat finished outputs. Remember them without putting signed URLs in the token.
    saved.update(key for job, r in results.items() if job in pending or not job for key in r.items)
    saved.update(mark for job, r in results.items() if job in unsure or not job for mark in r.marks.values())

    failures[:] = dict.fromkeys(failures)
    if not token and not files_to_save and not failures:
        msg = f"Returned no job ID: {compact(data)}. {_http.MAYBE_ACCEPTED}"
        raise BackendError(msg)
    if waiting:
        data["status"] = ", ".join(waiting)
    items = list(dict.fromkeys(files_to_save))
    files, urls = _io.save_media(items, request, job_id=token, failures=failures) if items else ((), ())
    if failures:
        worth_returning = files or (pending if submission else set(pending) - empty)
        if len(files) != len(items) or not worth_returning:
            if files:
                failures.append(f"Saved: {', '.join(map(str, files))}")
            if not token and "running" in outcomes:
                failures.append(_http.MAYBE_ACCEPTED)
            raise BackendError("\n".join(failures))
        data["failures"] = [redact_reply(f"Job {token or backend.name}: {failure}") for failure in failures]
    remaining = ",".join(pending)
    if remaining and saved:
        remaining += "#saved=" + ".".join(sorted(saved))
    next_id = redact(f"{op}:{remaining}") if remaining else None
    return MediaResult(backend.name, op, files, urls, job_id=next_id, raw=compact(data))
