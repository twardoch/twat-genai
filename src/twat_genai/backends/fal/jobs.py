# this_file: src/twat_genai/backends/fal/jobs.py
"""fal's queue: submit once, poll, fetch. The SDK is used for uploads only.

The SDK's own ``submit`` retries a failed POST up to ten times, which can pay for the
same job more than once, so jobs go through `_http.post` instead.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from twat_genai.backends import _http, _io
from twat_genai.backends.base import BackendError

QUEUE_URL = "https://queue.fal.run"
APP_NAMESPACES = ("workflows", "comfy")
RUNNING = ("IN_QUEUE", "IN_PROGRESS")


def auth_headers() -> dict[str, str]:
    """Return the authorization header for the queue."""
    return {"Authorization": f"Key {_io.api_key('FAL_KEY')}"}


def submit(endpoint: str, payload: dict[str, Any]) -> str:
    """Queue one paid job. The job ID is ``endpoint/request-id``, enough to find it again."""
    answer = _http.parse_json(_http.post(f"{QUEUE_URL}/{endpoint}", headers=auth_headers(), json=payload))
    if not (request_id := answer.get("request_id")):
        msg = f"fal accepted {endpoint} without returning a request ID; check your fal dashboard"
        raise BackendError(msg)
    return f"{endpoint}/{request_id}"


def submit_all(endpoint: str, payloads: Sequence[dict[str, Any]]) -> list[str]:
    """Queue several jobs; if one is refused, report the IDs of those already accepted."""
    job_ids: list[str] = []
    for payload in payloads:
        try:
            job_ids.append(submit(endpoint, payload))
        except BackendError as err:
            if not job_ids:
                raise
            msg = f"{err}\nAlready submitted, fetch with query: {','.join(job_ids)}"
            raise BackendError(msg) from err
    return job_ids


def job_url(job_id: str) -> str:
    """Rebuild a job's URL. fal keeps jobs under ``owner/app``, without the endpoint's sub-path."""
    *endpoint, request_id = job_id.strip().split("/")
    depth = 3 if endpoint[:1] and endpoint[0] in APP_NAMESPACES else 2
    if len(endpoint) < depth or not all([*endpoint, request_id]):
        msg = f"Not a fal job ID: {job_id!r}; expected owner/app/request-id"
        raise BackendError(msg)
    return f"{QUEUE_URL}/{'/'.join(endpoint[:depth])}/requests/{request_id}"


def fetch(job_id: str) -> dict[str, Any] | None:
    """Return a finished job's output, or None while it runs."""
    url, headers = job_url(job_id), auth_headers()
    state = _http.get_json(f"{url}/status", headers=headers)
    if state.get("status") in RUNNING:
        return None
    if state.get("status") != "COMPLETED" or state.get("error"):
        msg = f"fal reports {state.get('status')}: {state.get('error') or 'no details'}"
        raise BackendError(msg)
    return _http.get_json(url, headers=headers)


@dataclass
class Collected:
    """The state of several jobs when waiting ended."""

    done: dict[str, dict[str, Any]] = field(default_factory=dict)
    running: list[str] = field(default_factory=list)
    failed: dict[str, BackendError] = field(default_factory=dict)


def collect(job_ids: Sequence[str], timeout: float) -> Collected:
    """Wait for jobs up to ``timeout`` seconds overall. One failure does not hide the others."""
    collected = Collected()
    deadline = time.monotonic() + timeout
    for job_id in job_ids:
        try:
            output = _http.poll(lambda job_id=job_id: fetch(job_id), timeout=deadline - time.monotonic())  # type: ignore[misc]
        except BackendError as err:
            collected.failed[job_id] = err
            continue
        if output is None:
            collected.running.append(job_id)
        else:
            collected.done[job_id] = output
    return collected


def upload(data: bytes, mime: str) -> str:
    """Put an input image into fal storage and return its URL. Uploads are free."""
    fal_client = _io.require_extra("fal_client", "fal")
    try:
        return str(fal_client.SyncClient(key=_io.api_key("FAL_KEY")).upload(data, mime))
    except BackendError:
        raise
    except Exception as err:  # the SDK raises its own, httpx and OS errors
        msg = f"Upload to fal failed; nothing was submitted: {err}"
        raise BackendError(msg) from err
