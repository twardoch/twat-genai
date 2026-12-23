# this_file: tests/test_mcp_matching.py
"""Each requested job ends as exactly one of saved, failed or pending, whatever the reply looks like."""

import itertools
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tests import test_mcp_status
from tests.conftest import PNG, Wire
from tests.test_mcp_status import URL, reply
from twat_genai import BackendError, MediaRequest, MediaResult, generate, get_backend, query
from twat_genai.backends import _flow, _mcp_results

child = test_mcp_status.child
RUNNING = {"status": "running"}
FAILED = {"status": "failed", "error": "policy"}


def done(name: str, **extra: object) -> dict:
    return {"status": "completed", "url": f"https://media.test/{name}.png", **extra}


def collect(name: str, ids: list[str], data: dict, wait: float | None = None) -> MediaResult:
    return get_backend(name)._collect(MediaRequest("t2i", "cat"), ids, wait, data)


def pending(result: MediaResult) -> list[str]:
    return (result.job_id or "t2i:").partition("#")[0].removeprefix("t2i:").split(",")


# --- 1. Submission replies ---


@pytest.mark.parametrize("group", ["data", "results", "items", "jobs", "tasks", "generations", "creations"])
@pytest.mark.parametrize("word", ["status", "state"])
def test_submission_when_rows_use_different_id_fields_then_poll_all(child: Mock, group: str, word: str) -> None:
    submitted = {group: [{"job_id": "a", word: "running"}, {"id": "b", word: "running"}]}
    child.side_effect = [reply(submitted), reply(done("a", job_id="a")), reply(done("b", job_id="b"))]
    result = generate("t2i", "cat", backend="higgsfield")
    assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None
    assert result.raw["submission"] == submitted and "failures" not in result.raw


@pytest.mark.parametrize("group", ["data", "results", "items", "jobs"])
@pytest.mark.parametrize("mark", [{"type": "input"}, {"status": "uploaded"}, {"type": "INPUT", "status": "running"}])
@pytest.mark.parametrize("fallback", [True, False])
def test_job_ids_when_row_is_an_input_then_ignore_it(group: str, mark: dict, fallback: bool) -> None:
    rows = [{"job_id": "a", **RUNNING}, {"id": "input", "status": "completed", **mark}]
    assert _mcp_results.job_ids({group: rows}, fallback=fallback) == ["a"]
    # Without any other ID, an uploaded row may be the paid job. A row marked as an input never is.
    alone = ["input"] if fallback and "type" not in mark else []
    assert _mcp_results.job_ids({group: rows[1:]}, fallback=fallback) == alone


INPUT = "https://media.test/input.png"
INPUT_ROWS = [
    {"id": "P", "type": "input", "status": "uploaded", "url": INPUT},
    {"type": "input", "status": "completed", "url": INPUT},
    {"type": "input", "status": "running", "url": INPUT},
    {"type": "input", "url": INPUT},
]


@pytest.mark.parametrize("source", INPUT_ROWS)
@pytest.mark.parametrize("wait", [True, False])
def test_generate_when_reply_lists_an_input_then_ignore_it(child: Mock, source: dict, wait: bool, wire: Wire) -> None:
    child.side_effect = [
        reply({"items": [{"job_id": "J", **RUNNING}, source]}),
        reply({"job_id": "J", "status": "completed", "items": [source, {"url": URL}]}),
    ]
    result = generate("t2i", "cat", backend="higgsfield", wait=wait)
    assert "failures" not in result.raw and INPUT not in [str(r.url) for r in wire.requests]
    assert (result.job_id, result.urls) == ((None, (URL,)) if wait else ("t2i:J", ()))


@pytest.mark.parametrize("source", INPUT_ROWS)
@pytest.mark.parametrize("order", [1, -1])
def test_batch_when_reply_lists_an_input_then_match_the_others_by_position(
    child: Mock, source: dict, order: int, wire: Wire
) -> None:
    child.return_value = reply({"results": [source, done("a"), done("b")][::order]})
    result = query("magnific", "t2i:a,b")
    assert len(result.files) == 2 and result.job_id is None and "failures" not in result.raw
    assert INPUT not in [str(r.url) for r in wire.requests]


# --- 5. Flow tiles ---


@pytest.mark.parametrize("wait", [True, False])
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_flow_when_one_of_three_tiles_failed_then_save_the_others(
    child: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wait: bool, order: tuple[int, ...]
) -> None:
    def deliver(tile: str, *_: object) -> Path:
        path = tmp_path / f"tile-{tile}.png"
        path.write_bytes(PNG)
        return path

    download = Mock(side_effect=deliver)
    monkeypatch.setattr(_flow, "download", download)
    rows = [{"id": "a", **FAILED}, *({"id": i, "project": "p", "status": "completed"} for i in "bc")]
    child.return_value = reply([rows[i] for i in order])
    result = generate("t2i", "cat", backend="tobyflow", engine="oc", count=3, download_resolution="2k", wait=wait)
    assert sorted(call.args[0] for call in download.call_args_list) == ["b", "c"]
    assert len(result.files) == 2 and result.job_id is None and "'id': 'a'" in str(result.raw["failures"])
    child.assert_called_once()


# --- 6 and 7. Polling ---


def test_wait_when_finished_job_is_signed_again_then_keep_waiting_for_the_other(child: Mock) -> None:
    child.side_effect = [
        reply({"results": [done("a", identifier="a"), {"identifier": "b", **RUNNING}]}),
        reply({"results": [done("a-signed-again", identifier="a")]}),
        reply({"results": [done("a-third", identifier="a"), done("b", identifier="b")]}),
    ]
    result = collect("magnific", ["a", "b"], {}, 50)
    assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None
    assert child.call_count == 3


@pytest.mark.parametrize("extra", [{}, {"allTerminal": True}])
@pytest.mark.parametrize("omitted", ["a", "b"])
def test_wait_when_reply_omits_a_job_then_keep_waiting(child: Mock, omitted: str, extra: dict) -> None:
    other = "b" if omitted == "a" else "a"
    child.side_effect = [
        reply({"results": [done(other, identifier=other)], **extra}),
        reply({"results": [done(other, identifier=other), done(omitted, identifier=omitted)]}),
    ]
    result = collect("magnific", ["a", "b"], {}, 50)
    assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None


def test_wait_when_reply_names_no_job_yet_then_keep_waiting(child: Mock) -> None:
    child.side_effect = [reply({"results": []}), reply({"results": []}), reply({"results": [done("a")]})]
    result = collect("magnific", ["a"], {}, 50)
    assert result.urls == (done("a")["url"],) and result.job_id is None and child.call_count == 3


def test_query_when_extra_row_has_no_name_then_report_it(child: Mock) -> None:
    rows = [done("a", identifier="a"), done("b", identifier="b"), done("x")]
    child.return_value = reply({"results": rows})
    result = query("magnific", "t2i:a,b")
    assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None
    assert "x.png" in str(result.raw["failures"])


def test_wait_when_job_never_appears_then_return_it_at_the_limit(child: Mock) -> None:
    child.return_value = reply({"results": [done("a", identifier="a")]})
    result = collect("magnific", ["a", "b"], {}, 20)
    assert result.job_id == "t2i:b" and result.urls == (done("a")["url"],) and child.call_count > 2


def test_generate_when_submission_reply_has_one_finished_job_then_wait_for_the_other(child: Mock) -> None:
    submitted = {"results": [done("a", job_id="a"), {"job_id": "b", **RUNNING}]}
    child.side_effect = [reply(submitted), reply(RUNNING), reply(done("b"))]
    result = generate("t2i", "cat", backend="higgsfield")
    assert result.urls == (done("a")["url"], done("b")["url"]) and result.job_id is None
    assert [call.args[0][-1] for call in child.call_args_list[1:]] == ["b", "b"]


def test_wait_when_single_job_repeats_an_output_signed_again_then_save_it_once(child: Mock) -> None:
    child.side_effect = [
        reply({"generations": [done("g1"), RUNNING]}),
        reply({"generations": [{**done("g1"), "url": done("g1")["url"] + "?sig=2"}, done("g2")]}),
    ]
    result = collect("pollo", ["a"], {}, 50)
    assert result.urls == (done("g1")["url"] + "?sig=2", done("g2")["url"])


# --- 8. Decorated IDs and status words ---


def test_kling_when_clean_job_finished_then_not_pending(child: Mock) -> None:
    works = [{"url": URL + "?marked", "urlWithoutWatermark": URL}]
    data = {"generationId": "G", "status": "succeed", "works": works}
    result = collect("kling", ["clean:G"], data)
    assert result.urls == (URL,) and result.job_id is None
    child.assert_not_called()


def test_tobyflow_when_reply_names_plain_id_then_not_pending(child: Mock) -> None:
    job = "J%2F1?runner_id=r&provider=flow&size=2k"
    result = collect("tobyflow", [job], {"job_id": "J/1", **done("x")})
    assert result.files and result.job_id is None
    result = collect("tobyflow", [job], {"job_id": "other", **done("x")})
    assert not result.files and result.job_id == f"t2i:{job}" and "other" in str(result.raw["failures"])


@pytest.mark.parametrize(("word", "left"), [("ready", None), ("ok", None), ("running", "t2i:J"), ("In Queue", "t2i:J")])
@pytest.mark.usefixtures("child")
def test_submission_when_side_task_has_a_status_then_only_known_words_mean_running(word: str, left: str | None) -> None:
    result = collect("higgsfield", ["J"], {"job_id": "J", **done("x"), "creation": {"status": word}})
    assert result.files and (result.job_id and result.job_id.partition("#")[0]) == left


# --- 9. Rows for other jobs ---


@pytest.mark.parametrize("extra", [{}, {"allTerminal": True}])
@pytest.mark.parametrize("stranger", [done("c"), FAILED, RUNNING])
def test_query_when_row_names_another_job_then_report_and_keep_ours(child: Mock, extra: dict, stranger: dict) -> None:
    child.return_value = reply({"results": [done("a", identifier="a"), {"identifier": "c", **stranger}], **extra})
    result = query("magnific", "t2i:a,b")
    assert result.urls == (done("a")["url"],) and result.job_id == "t2i:b"
    assert "'identifier': 'c'" in str(result.raw["failures"])


@pytest.mark.parametrize(
    "answer",
    [
        done("c", job_id="c"),
        {"results": [done("c", job_id="c")]},
        {"status": "completed", "results": [{"job_id": "c", "url": URL}]},
        {"status": "completed", "data": {"job_id": "c", "url": URL}},
    ],
)
def test_query_when_only_another_job_answers_then_save_nothing(child: Mock, answer: dict, wire: Wire) -> None:
    child.return_value = reply(answer)
    result = query("higgsfield", "t2i:a")
    assert result.job_id == "t2i:a" and not result.files and not wire.requests
    assert "'job_id': 'c'" in str(result.raw["failures"])


def test_query_when_unmarked_row_names_another_job_then_save_only_ours(child: Mock) -> None:
    rows = [{"job_id": "a", "url": URL}, {"job_id": "c", "url": done("c")["url"]}]
    child.return_value = reply({"status": "completed", "results": rows})
    result = query("higgsfield", "t2i:a")
    assert result.urls == (URL,) and result.job_id is None and "'job_id': 'c'" in str(result.raw["failures"])


@pytest.mark.parametrize(
    "answer",
    [
        done("x", video_id="v1"),
        {"job_id": "a", "generations": [done("x", generationId="g1")]},
        {"results": [done("x", id="p1")]},
    ],
)
def test_query_when_row_names_its_output_then_it_is_still_ours(child: Mock, answer: dict) -> None:
    child.return_value = reply(answer)
    result = query("higgsfield", "t2i:a")
    assert result.urls == (done("x")["url"],) and result.job_id is None and "failures" not in result.raw


def test_query_when_outputs_share_the_job_id_then_save_all(child: Mock) -> None:
    child.return_value = reply({"results": [done("x", id="a"), done("y", id="a")]})
    result = query("higgsfield", "t2i:a")
    assert result.urls == (done("x")["url"], done("y")["url"]) and result.job_id is None


@pytest.mark.parametrize(
    ("backend", "answer"),
    [
        ("pixverse", {"status": "completed", "video_id": "V", "video_url": URL}),
        ("pollo-cli", {"generations": [{"generationId": "g1", "status": "succeed", "url": URL}]}),
    ],
)
def test_query_when_native_cli_names_the_output_then_save_it(child: Mock, backend: str, answer: dict) -> None:
    child.return_value = reply(answer)
    result = query(backend, "t2v:T")
    assert result.urls == (URL,) and result.job_id is None and "failures" not in result.raw


def test_wait_when_unnamed_output_is_later_named_then_save_it_once(child: Mock) -> None:
    signed = {**done("a", identifier="a"), "url": done("a")["url"] + "?sig=2"}
    child.side_effect = itertools.chain(
        [reply({"results": [done("a")]})],
        itertools.repeat(reply({"results": [signed, {"identifier": "b", **RUNNING}]})),
    )
    result = collect("magnific", ["a", "b"], {}, 20)
    assert result.urls == (signed["url"],) and result.job_id and pending(result) == ["b"]


# --- The invariant ---

ROWS = {"done": done, "failed": lambda _: FAILED, "running": lambda _: RUNNING}
ENDS = {"done": "saved", "failed": "failed", "running": "pending", "missing": "pending", "foreign": "pending"}
CASES = [*ROWS, "missing", "foreign"]


def row(job: str, case: str, field: str) -> dict | None:
    if case == "missing":
        return None
    if case == "foreign":
        return {field: f"not-{job}", **done(f"not-{job}")}
    return {field: job, **ROWS[case](job)}


def check(call: object, expected: dict[str, str], wire: Wire) -> None:
    """A job is pending if the token names it, saved if its own file arrived, and otherwise failed out loud."""
    try:
        result = call()
    except BackendError as exc:
        assert "saved" not in expected.values() and "pending" not in expected.values()
        assert all(job in str(exc) for job in expected) and not wire.requests
        return
    left, failures = pending(result), str(result.raw.get("failures", ""))
    ends = {}
    for job in expected:
        ways = [
            name
            for name, happened in {
                "saved": done(job)["url"] in result.urls,
                "failed": f"FAILED-{job}" in failures,
                "pending": job in left,
            }.items()
            if happened
        ]
        assert len(ways) == 1, f"{job} ended as {ways}: {result}"
        ends[job] = ways[0]
    assert ends == expected
    assert len(result.files) == list(expected.values()).count("saved") == len(wire.requests)
    assert not any("not-" in str(url) for url in result.urls)


def replies(cases: dict[str, str], name: str) -> object:
    """Answer each lookup from the same table, so batch and single backends see the same facts."""
    field = "identifier" if name == "magnific" else "job_id"
    rows = {job: row(job, case, field) for job, case in cases.items()}
    for job, value in rows.items():
        if value and value.get("status") == "failed":
            value["error"] = f"FAILED-{job}"

    def execute(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        asked = json.loads(args[args.index("--identifiers") + 1]) if name == "magnific" else [args[-1]]
        answers = [rows[job] for job in rows if job in asked and rows[job]]
        return reply({"results": [*answers, INPUT_ROWS[0]] if answers else []})

    return execute


@pytest.mark.parametrize("name", ["magnific", "higgsfield"])
@pytest.mark.parametrize("wait", [0, 45])
@pytest.mark.parametrize("cases", list(itertools.product(CASES, repeat=2)), ids="-".join)
def test_every_job_ends_exactly_once(
    child: Mock, name: str, wait: float, cases: tuple[str, str], monkeypatch: pytest.MonkeyPatch, wire: Wire
) -> None:
    table = dict(zip("ab", cases, strict=True))
    child.side_effect = replies(table, name)
    check(lambda: collect(name, ["a", "b"], {}, wait), {job: ENDS[case] for job, case in table.items()}, wire)


@pytest.mark.parametrize("order", list(itertools.permutations("abc")), ids="".join)
@pytest.mark.parametrize("cases", [("done", "failed", "running"), ("done", "done", "foreign"), ("done",) * 3])
def test_every_job_ends_once_in_any_row_order(
    child: Mock, order: tuple[str, ...], cases: tuple[str, ...], wire: Wire
) -> None:
    table = dict(zip("abc", cases, strict=True))
    child.side_effect = replies({job: table[job] for job in order}, "magnific")
    check(lambda: query("magnific", "t2i:a,b,c"), {job: ENDS[case] for job, case in table.items()}, wire)


@pytest.mark.parametrize("polls", list(itertools.product(["", "a", "b", "ab", "ba"], repeat=2)))
def test_every_job_ends_once_when_polls_are_partial(child: Mock, polls: tuple[str, ...], wire: Wire) -> None:
    """A poll names the jobs that are finished. The others are running or left out in turn."""
    answers = []
    for number, finished in enumerate(polls):
        rows = [{"identifier": j, **done(j), "signed": number} for j in finished]
        if number % 2 == 0:
            rows += [{"identifier": j, **RUNNING} for j in "ab" if j not in finished]
        answers.append(reply({"results": rows or [{"identifier": "a", **RUNNING}]}))
    child.side_effect = itertools.chain(answers, itertools.repeat(answers[-1]))
    seen = set("".join(polls))
    check(lambda: collect("magnific", ["a", "b"], {}, 14), {j: "saved" if j in seen else "pending" for j in "ab"}, wire)


@pytest.mark.parametrize("cases", list(itertools.product(ROWS, repeat=2)), ids="-".join)
def test_submission_never_loses_a_job(child: Mock, cases: tuple[str, str]) -> None:
    """A submission reply keeps failed IDs too, because only a status reply is final."""
    rows = [row(job, case, "job_id") for job, case in zip("ab", cases, strict=True)]
    child.return_value = reply({"results": rows})
    result = generate("t2i", "cat", backend="higgsfield", wait=False)
    left = pending(result)
    for job, case in zip("ab", cases, strict=True):
        assert (job in left) == (case != "done") and (done(job)["url"] in result.urls) == (case == "done")
    child.assert_called_once()


def test_batch_when_status_cannot_be_read_then_keep_unfinished_jobs(child: Mock) -> None:
    child.side_effect = [
        reply({"results": [done("a", identifier="a"), {"identifier": "b", **RUNNING}]}),
        *[subprocess.TimeoutExpired([], 1)] * 10,
    ]
    result = collect("magnific", ["a", "b"], {}, 90)
    assert result.job_id == "t2i:b" and result.urls == (done("a")["url"],)


def test_batch_when_one_finished_job_has_no_media_then_keep_only_that_one(child: Mock) -> None:
    child.return_value = reply({"results": [{"identifier": "a", "status": "completed"}, done("b", identifier="b")]})
    result = query("magnific", "t2i:a,b")
    assert result.job_id == "t2i:a" and result.urls == (done("b")["url"],) and "No media" in str(result.raw["failures"])


def test_batch_when_unnamed_rows_are_ambiguous_then_keep_ids_and_save_once(child: Mock, wire: Wire) -> None:
    child.return_value = reply({"results": [done("x")]})
    first = query("magnific", "t2i:a,b")
    assert first.urls == (done("x")["url"],) and pending(first) == ["a", "b"]
    again = query("magnific", first.job_id)
    assert not again.files and pending(again) == ["a", "b"] and len(wire.requests) == 1


def test_batch_when_download_fails_then_error_names_every_job(child: Mock, wire: Wire) -> None:
    child.return_value = reply({"results": [done("a", identifier="a"), {"identifier": "b", **RUNNING}]})
    wire.handler = lambda request: httpx.Response(404)
    with pytest.raises(BackendError, match="t2i:a,b"):
        query("magnific", "t2i:a,b")
