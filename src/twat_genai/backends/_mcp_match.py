# this_file: src/twat_genai/backends/_mcp_match.py
"""Decide which requested job each row of an account reply answers.

The rules that `_mcp_jobs` relies on:

- A row belongs to a job only if it names it, or if it names nothing and no other job can be meant.
- A row that names a job nobody asked for is never treated as ours.
- A requested job without a row stays without an answer, so its ID survives.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

from twat_genai.backends._mcp_results import (
    GENERIC,
    HANDLES,
    JOB_GROUPS,
    RESULT_FIELDS,
    Data,
    Status,
    batch_rows,
    field_ids,
    job_ids,
    media,
)

# These may identify one output of a job that is itself known by a job or task ID.
OUTPUT_HANDLES = ("generationId", "generation_id", "video_id")
JOB_HANDLES = ("job_id", "jobId", "task_id", "taskId")


class Match(NamedTuple):
    own: dict[str, list[Status]]  # by job as requested. An empty list means no answer
    loose: list[Status]  # finished or failed, but it could belong to several of our jobs
    others: list[Status]  # rows for jobs we did not ask for


def match(
    asked: list[str],
    reply: Data,
    states: list[Status],
    *,
    requested: list[str] | None = None,
    plain: Callable[[str], str] = str,
    id_field: str = "",
) -> Match:
    """Match by ID, then by position if the reply has exactly one row for each job."""
    own: dict[str, list[Status]] = {job: [] for job in asked}
    if not asked:
        return Match({"": states}, [], [])
    known = {plain(job): job for job in requested or asked}
    layers = [reply, *reply.get("reports", [])]
    named_by_reply = any(i in known for layer in layers for i in field_ids(layer, JOB_HANDLES))
    by_job = named_by_reply or id_field in JOB_HANDLES
    handles = tuple(key for key in HANDLES if not (by_job and key in OUTPUT_HANDLES))

    def owners(row: Data) -> set[str]:
        return {known[i] for i in field_ids(row, (*HANDLES, *GENERIC)) if i in known}

    def foreign(row: Data) -> bool:
        return bool(field_ids(row, handles)) and not owners(row)

    others: list[Status] = []
    found: list[tuple[Status, set[str]]] = []
    for whole in states:
        state = whole
        if foreign(state.body):
            others.append(state)
            continue
        if state.outcome == "completed":
            removed: list[Data] = []
            state = state._replace(body=_without(state.body, foreign, removed))
            others.extend(Status("completed", state.word, row) for row in removed)
            if removed and not media(state.body):
                continue
        # A failed or running envelope around status rows speaks for itself, not for its rows.
        nested = [] if batch_rows(state.body) else job_ids(state.body, fallback=False)
        found.append((state, owners(state.body) or {known[i] for i in nested if i in known}))

    # If one row names a job by ID, the rows are jobs, and another ID is another job.
    rows_are_jobs = not named_by_reply and any(jobs and s.position is not None for s, jobs in found)
    unnamed = []
    for state, jobs in found:
        if len(jobs) == 1:
            own.setdefault(jobs.pop(), []).append(state)
        elif not jobs and rows_are_jobs and state.position is not None and field_ids(state.body, GENERIC):
            others.append(state)
        elif len(asked) == 1:
            own[asked[0]].append(state)
        else:
            unnamed.append(state)
    return Match(own, _share(own, unnamed, states, positional=not others), others)


def _share(
    own: dict[str, list[Status]], unnamed: list[Status], states: list[Status], *, positional: bool
) -> list[Status]:
    """Spread unnamed states over the jobs without an answer. Return those that fit no single job."""
    missing = [job for job, answers in own.items() if not answers]
    rows = [s for s in states if s.position]
    if positional and len(rows) == len(own):
        for job, state in zip(missing, [s for s in unnamed if s.position], strict=False):
            own[job].append(state)
            unnamed.remove(state)
    loose = []
    for state in unnamed:
        if not rows and state.outcome != "completed":
            for job in missing:
                own[job].append(state)
        elif state.outcome in ("completed", "failed"):
            loose.append(state)
    return loose


def _without(body: Data, foreign: Callable[[Data], bool], removed: list[Data]) -> Data:
    """Take other jobs' rows out of the result containers. Leave inputs and metadata alone."""

    def clean(value: Any) -> Any:
        if isinstance(value, list):
            return [clean(item) for item in value if not drop(item)]
        if isinstance(value, dict):
            return None if drop(value) else _without(value, foreign, removed)
        return value

    def drop(value: object) -> bool:
        if isinstance(value, dict) and foreign(value):
            removed.append(value)
            return True
        return False

    return {key: clean(value) if key in (*RESULT_FIELDS, *JOB_GROUPS) else value for key, value in body.items()}
