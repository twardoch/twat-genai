# this_file: src/twat_genai/backends/_mcp_match.py
"""Decide which requested job each row of an account reply answers.

The outermost row that names a requested job owns everything inside it, whatever IDs its outputs have.
Only if no enclosing row names one of our jobs does each row speak for itself:

- A row that names a job nobody asked for is never treated as ours.
- A row without a name is ours if only one job can be meant, or by position if there is one row for each job.
- A requested job without a row stays without an answer, so its ID survives.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

from twat_genai.backends._mcp_results import (
    GENERIC,
    HANDLES,
    JOB_FIELDS,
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
    unnamed: frozenset[str] = frozenset()  # jobs with an answer that did not name them
    guessed: frozenset[str] = frozenset()  # the ones among them matched by position


def match(
    asked: list[str],
    reply: Data,
    states: list[Status],
    *,
    requested: list[str] | None = None,
    plain: Callable[[str], str] = str,
    id_field: str = "",
    batch: bool = False,
) -> Match:
    """Sort states into our jobs, other jobs and those that fit several of ours.

    With ``batch`` the provider names jobs by ``identifier``, and another handle around the rows names the request.
    """
    own: dict[str, list[Status]] = {job: [] for job in asked}
    if not asked:
        return Match({"": states}, [], [])
    # Two requests can be variants of one provider job. Prefer the one this lookup is about.
    known: dict[str, list[str]] = {}
    for job in requested or asked:
        known.setdefault(plain(job), []).append(job)
    known = {name: [job for job in jobs if job in own] or jobs for name, jobs in known.items()}
    handles = tuple(key for key in HANDLES if not (id_field in JOB_HANDLES and key in OUTPUT_HANDLES))

    def named(row: Data) -> set[str]:
        return known.keys() & field_ids(row, (*HANDLES, *GENERIC))

    def foreign(row: Data) -> bool:
        return bool(field_ids(row, handles)) and not named(row)

    def foreign_output(row: Data) -> bool:
        """One lookup may return outputs with their own handles. A status or a job or task ID still names a job."""
        return foreign(row) and (len(asked) > 1 or bool(row.keys() & {"status", "state", *JOB_FIELDS}))

    def sibling(owner: str, row: Data) -> bool:
        names = named(row)
        return len(names) == 1 and owner not in names

    def names_request(row: Data) -> bool:
        return (
            batch
            and not row.keys() & {"status", "state", "identifier"}
            and not any(field_ids(state.body, handles) for state in states)
        )

    def parent(rows: tuple[Data, ...]) -> str:
        """The one requested job that these enclosing rows name. A list of IDs names no single owner."""
        for row in rows:
            single = {key: value for key, value in row.items() if not isinstance(value, list)}
            if len(names := named(single)) == 1:
                return names.pop()
        return ""

    whole_reply = parent((reply, *reply.get("reports", [])))
    others: list[Status] = []
    found: list[tuple[Status, set[str], bool]] = []
    for state in states:
        names = named(state.body)
        if owner := parent(state.envelope):
            if sibling(owner, state.body):
                found.append((state, names, True))  # another requested job inside this one's reply
                continue
            body = state.body
            if state.outcome == "completed":
                siblings: list[Data] = []
                body = _without(body, partial(sibling, owner), siblings)
                found.extend((Status("completed", state.word, row), named(row), True) for row in siblings)
                if siblings and not media(body):
                    continue
            found.append((state._replace(body=body), {owner}, True))
            continue
        elsewhere = any(foreign(row) and not names_request(row) for row in state.envelope)
        if not names and (foreign(state.body) or (elsewhere and len(asked) == 1)):
            if whole_reply and not elsewhere:
                found.append((state, {whole_reply}, False))
            else:
                others.append(state)
            continue
        body = state.body
        if state.outcome == "completed" and not names:
            removed: list[Data] = []
            ours = known.keys() & job_ids(body)
            body = _without(body, foreign if ours else foreign_output, removed)
            others.extend(Status("completed", state.word, row) for row in removed)
            if removed and not media(body):
                continue
        # A failed or running envelope around status rows speaks for itself, not for its rows.
        nested = [] if batch_rows(body) else job_ids(body, fallback=False)
        found.append((state._replace(body=body), names or (known.keys() & nested), True))

    # If one row names a job by ID, the rows are jobs, and another ID is another job.
    rows_are_jobs = not whole_reply and any(names and s.position is not None for s, names, _ in found)
    unnamed: set[str] = set()
    unclear = []
    for state, names, certain in found:
        jobs = known[min(names)] if len(names) == 1 else []
        if not names and rows_are_jobs and state.position is not None and field_ids(state.body, GENERIC):
            others.append(state)
        elif jobs or len(asked) == 1:
            for job in jobs or asked:
                own.setdefault(job, []).append(state)
                if not (jobs and certain):
                    unnamed.add(job)
        else:
            unclear.append(state)
    guessed = _by_position(own, unclear, states) if not others else set()
    return Match(own, _share(own, unclear, states), others, frozenset(unnamed | guessed), frozenset(guessed))


def _by_position(own: dict[str, list[Status]], unclear: list[Status], states: list[Status]) -> set[str]:
    """Give each job without an answer the row in its place, if the reply has one row for each job."""
    missing = [job for job, answers in own.items() if not answers]
    guessed: set[str] = set()
    if len([s for s in states if s.position]) == len(own):
        for job, state in zip(missing, [s for s in unclear if s.position], strict=False):
            own[job].append(state)
            unclear.remove(state)
            guessed.add(job)
    return guessed


def _share(own: dict[str, list[Status]], unclear: list[Status], states: list[Status]) -> list[Status]:
    """A reply without rows answers for every job. Return other states that fit no single job."""
    missing = [job for job, answers in own.items() if not answers]
    rows = any(s.position for s in states)
    loose = []
    for state in unclear:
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
