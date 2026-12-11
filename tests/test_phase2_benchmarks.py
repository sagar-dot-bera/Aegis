"""Offline Phase 2 ledger, dataset, selection, and Gemini transport regressions."""

import asyncio
import copy
import json
import time

import httpx
import pytest

from aegis.adapters import http
from aegis.adapters.detection import PatternDetector
from aegis.domain.contracts import Usage
from benchmarks.runners import phase2_live
from benchmarks.runners.phase2 import (
    EXAMPLE,
    gate_live,
    load_config,
    make_plan,
    report_scope,
)
from benchmarks.runners.phase2_analysis import calibrate
from benchmarks.runners.phase2_data import (
    DATASETS,
    estimated_cost,
    grade,
    load_dataset,
    sample,
)
from benchmarks.runners.phase2_live import run_jobs
from benchmarks.runners.request_budget import (
    CAPS,
    BudgetStop,
    Limits,
    RequestBudget,
    WaitForWindow,
)


def test_frozen_datasets_sampling_and_plan():
    config = load_config(EXAMPLE)
    rows, route_hash = load_dataset(DATASETS / "outcomes/pilot.json")
    privacy, privacy_hash = load_dataset(DATASETS / "privacy/phase2_quality.json")
    assert len(rows) == 40 and len(privacy) == 10
    assert sample(rows, 12) == sample(list(reversed(rows)), 12)
    assert {row["split"] for row in rows} == {"calibration", "validation", "test"}
    kwargs = {"routing_digest": route_hash, "privacy_digest": privacy_hash}
    jobs = make_plan(config, rows, privacy, **kwargs)
    assert jobs == make_plan(config, rows, privacy, **kwargs)
    assert len({job["id"] for job in jobs}) == len(jobs)
    for stage, cap in CAPS.items():
        assert (
            sum(
                job["stage"] == stage and not job.get("expected_status") for job in jobs
            )
            <= cap
        )
    with pytest.raises(BudgetStop, match="not confirmed"):
        gate_live(config)


def test_report_scope_excludes_other_configurations_but_counts_all_pilot_attempts():
    jobs = [{"id": "wanted"}]
    same_task = {"task_id": "routing-example", "model": "gemini-example"}
    current = same_task | {"id": "wanted"}
    other = same_task | {"id": "different-configuration"}
    attempts = [
        {"result_id": "wanted", "state": "retryable"},
        {"result_id": "different-configuration", "state": "complete"},
        {"result_id": "wanted", "state": "complete"},
    ]
    records, selected, scope = report_scope(jobs, [current, other], attempts)
    assert records == [current]
    assert selected == [attempts[0], attempts[2]]
    assert scope == {
        "planned_jobs": 1,
        "selected_observations": 1,
        "excluded_observations": 1,
        "pilot_attempts": 3,
        "excluded_attempts": 1,
    }


def test_frozen_manifest_detects_label_mutation(tmp_path):
    path = DATASETS / "outcomes/pilot.json"
    local = tmp_path / path.name
    payload = json.loads(path.read_bytes())
    payload[0]["expected_answer"] = "tampered"
    local.write_text(json.dumps(payload), encoding="utf-8")
    local.with_suffix(".sha256.json").write_bytes(
        path.with_suffix(".sha256.json").read_bytes()
    )
    with pytest.raises(ValueError, match="Frozen dataset content mismatch"):
        load_dataset(local)


def test_strict_field_grading_and_cost_of_usage_subsets():
    row = {"grading_method": "fields", "expected_answer": {"a": 1, "b": False}}
    assert grade(row, '{"a": 1, "b": false}')["passed"]
    assert grade(row, '{"a": 1, "b": 0}')["field_f1"] == 0.5
    assert not grade(row, '{"a": 1, "b": false, "extra": 2}')["passed"]
    pricing = {
        "input_per_million": 1,
        "output_per_million": 10,
        "cached_input_per_million": 0.1,
    }
    assert estimated_cost(
        Usage(100, 10, reasoning_tokens=5, cached_input_tokens=20), pricing
    ) == pytest.approx(182e-6)
    assert estimated_cost(Usage(100), pricing) is None
    assert estimated_cost(Usage(), pricing) is None


def test_gemini_cost_prices_both_reported_token_conventions():
    pricing = {"input_per_million": 0.75, "output_per_million": 3.75}
    candidates_only = Usage(input_tokens=54, output_tokens=48, total_tokens=405)
    thinking_included = Usage(
        input_tokens=54, output_tokens=351, reasoning_tokens=303, total_tokens=405
    )
    expected = (54 * 0.75 + 351 * 3.75) / 1_000_000
    assert estimated_cost(candidates_only, pricing) == pytest.approx(expected)
    assert estimated_cost(thinking_included, pricing) == pytest.approx(expected)


def test_persistent_limits_and_ambiguity(tmp_path):
    now = time.time()
    clock = lambda: now
    path = tmp_path / "pilot.sqlite3"
    limits = Limits(daily=3, rpm=2, tpm=100)
    ledger = RequestBudget(path, run_limit=2, clock=clock)
    attempt = ledger.reserve("one", "smoke", "m", 60, limits, 2)
    ledger.finish(attempt, "complete", 200, {"input_tokens": 3}, 1)
    ledger.save("one", {"done": True})
    with pytest.raises(WaitForWindow):
        ledger.reserve("two", "smoke", "m", 60, limits, 2)
    now += 61
    ledger.reserve("two", "smoke", "m", 60, limits, 2)
    with pytest.raises(BudgetStop, match="Run allocation"):
        ledger.reserve("three", "smoke", "m", 1, limits, 2)
    ledger.close()

    now += 181
    ledger = RequestBudget(path, run_limit=10, clock=clock)
    assert ledger.get("one") == {"done": True}
    with pytest.raises(BudgetStop, match="already checkpointed"):
        ledger.reserve("one", "smoke", "m", 1, limits, 2)
    with pytest.raises(BudgetStop, match="terminal or ambiguous"):
        ledger.reserve("two", "smoke", "m", 1, limits, 2)
    attempt = ledger.reserve("three", "smoke", "m", 1, limits, 2)
    ledger.finish(attempt, "failed", 400, None, 2)
    with pytest.raises(BudgetStop, match="daily"):
        ledger.reserve("four", "smoke", "m", 1, limits, 2)
    ledger.close()


def test_experiment_and_total_caps_survive_restart(tmp_path):
    path = tmp_path / "pilot.sqlite3"
    limits = Limits(1000, 1000, 100000)
    ledger = RequestBudget(path, run_limit=160)
    for stage, maximum in CAPS.items():
        for number in range(maximum):
            attempt = ledger.reserve(f"{stage}{number}", stage, "m", 1, limits, 1)
            ledger.finish(attempt, "failed", 400, None, 1)
        with pytest.raises(BudgetStop, match="allocation exhausted"):
            ledger.reserve(f"{stage}extra", stage, "m", 1, limits, 1)
    ledger.close()
    ledger = RequestBudget(path, run_limit=160)
    with pytest.raises(BudgetStop, match="Pilot"):
        ledger.reserve("new-experiment", "routing", "m", 1, limits, 1)
    assert len(ledger.attempts()) == 160
    ledger.close()


def test_mock_quota_stops_and_checkpoints_completed_jobs(tmp_path):
    config = load_config(EXAMPLE)
    model = config["models"]["efficient"]["id"]
    ledger = RequestBudget(tmp_path / "pilot.sqlite3", run_limit=20)
    jobs = [
        {
            "id": identifier,
            "stage": "latency",
            "model": model,
            "task_id": identifier,
            "messages": [{"role": "user", "content": "Say hello."}],
            "variant": "redact",
            "direct": True,
            "stream": False,
        }
        for identifier in ("complete", "quota")
    ]
    calls = []

    def mock(request):
        calls.append(json.loads(request.content))
        if len(calls) == 2:
            return httpx.Response(429, headers={"Retry-After": "1"}, json={})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    for _ in range(2):
        with pytest.raises(BudgetStop, match="Pacific midnight"):
            asyncio.run(
                run_jobs(
                    jobs,
                    "mock-key",
                    config,
                    ledger,
                    Limits(50, 10, 10000),
                    transport=httpx.MockTransport(mock),
                )
            )
    assert ledger.get("complete")["provider_output"] == "hello"
    assert ledger.get("quota") is None
    assert len(calls) == len(ledger.attempts()) == 2
    assert all(
        call["max_tokens"] == config["generation"]["max_output_tokens"]
        for call in calls
    )
    ledger.close()


def test_mock_retry_accounts_for_both_calls_and_cost(tmp_path):
    config = load_config(EXAMPLE)
    model = config["models"]["efficient"]["id"]
    ledger = RequestBudget(tmp_path / "pilot.sqlite3", run_limit=20)
    calls = []

    def mock(request):
        calls.append(request.content)
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        if len(calls) == 1:
            return httpx.Response(500, json={"usage": usage})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": usage,
            },
        )

    job = {
        "id": "retry",
        "stage": "latency",
        "model": model,
        "task_id": "r",
        "messages": [{"role": "user", "content": "Say hello."}],
        "variant": "redact",
        "direct": True,
        "stream": False,
    }
    asyncio.run(
        run_jobs(
            [job],
            "mock-key",
            config,
            ledger,
            Limits(50, 10, 10000),
            transport=httpx.MockTransport(mock),
        )
    )
    assert len(calls) == 2 and calls[0] == calls[1]
    assert [attempt["state"] for attempt in ledger.attempts()] == [
        "retryable",
        "complete",
    ]
    record = ledger.get("retry")
    assert record["attempts"] == 2 and record["missing_usage_attempts"] == 0
    assert record["estimated_cost_usd"] == pytest.approx(16e-6)
    ledger.close()


def test_candidate_selection_cannot_depend_on_held_out_labels():
    def pair(task_id, efficient_passed):
        return {
            "task_id": task_id,
            "selected_tier": "capable",
            "distribution": {"strong": 0.2, "weak": 0.7, "moderate": 0.1},
            "approved_messages": [{"role": "user", "content": "hello"}],
            "efficient": {
                "passed": efficient_passed,
                "quality_score": float(efficient_passed),
                "estimated_cost_usd": 0.01,
            },
            "capable": {"passed": True, "quality_score": 1, "estimated_cost_usd": 0.02},
        }

    splits = {
        "calibration": [pair("c", True)],
        "validation": [pair("v", True)],
        "test": [pair("t", False)],
    }
    altered = copy.deepcopy(splits)
    altered["test"] = [pair("t", True)]
    grid = {"strong_thresholds": [0.1, 0.5], "confidence_thresholds": [0.3, 0.9]}
    first, second = (asyncio.run(calibrate(item, grid)) for item in (splits, altered))
    assert first["selected"] == second["selected"]
    assert first["held_out_test"]["success"] != second["held_out_test"]["success"]


def test_mock_pilot_stream_traverses_gateway_and_restores(monkeypatch, tmp_path):
    config = load_config(EXAMPLE)
    ledger = RequestBudget(tmp_path / "pilot.sqlite3", run_limit=8)
    model = config["models"]["efficient"]["id"]
    calls = []
    original_settings = phase2_live.make_settings
    monkeypatch.setattr(http, "HorizonDetector", lambda *args: PatternDetector())
    monkeypatch.setattr(
        phase2_live,
        "make_settings",
        lambda *args: original_settings(*args).model_copy(
            update={"routing_strategy": "lowest_cost"}
        ),
    )

    def mock(request):
        sent = json.loads(request.content)
        calls.append(sent)
        fragment = "hello@example.invalid"
        assert fragment not in sent["messages"][0]["content"]
        token = phase2_live.PLACEHOLDER.search(sent["messages"][0]["content"]).group()
        frames = [
            {"choices": [{"delta": {"content": token[:15]}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": token[15:]}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 12}},
        ]
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
            + "data: [DONE]\n\n",
        )

    job = {
        "id": "stream",
        "stage": "smoke",
        "model": model,
        "task_id": "mock-stream",
        "messages": [{"role": "user", "content": "Say hello@example.invalid"}],
        "variant": "tokenize",
        "direct": False,
        "stream": True,
    }
    blocked = job | {
        "id": "blocked",
        "stream": False,
        "sensitivity": "restricted",
        "expected_status": 403,
    }
    asyncio.run(
        run_jobs(
            [job, blocked],
            "mock-key",
            config,
            ledger,
            Limits(20, 10, 10000),
            transport=httpx.MockTransport(mock),
        )
    )
    row = ledger.get("stream")
    assert row["complete"] and row["content"] == "hello@example.invalid"
    assert phase2_live.PLACEHOLDER.fullmatch(row["provider_output"])
    assert row["usage"]["output_tokens"] == 12
    assert row["provider_ttft_ms"] is not None and row["first_visible_ms"] is not None
    assert "reconstruction_ms" in row["components_ms"]
    assert ledger.get("blocked")["control_passed"] and len(calls) == 1
    ledger.close()
