import json
import threading
import time
from pathlib import Path

import pandas as pd

from WebOSWorld.tau.bulk_collect import (
    BulkTauCollectionConfig,
    build_collect_one_task,
    build_missing_tau_rl_parquet,
    is_completed_task_output,
    is_strict_accepted_task_output,
    load_strict_accepted_task_ids_from_tau_roots,
    load_task_ids_from_rl_parquet,
    load_tasks_by_id_from_task_file,
    run_bulk_tau_collection,
    select_task_ids_for_collection,
)
from WebOSWorld.tau.tau_collect import WebGymTauTrajectory


def _trajectory(
    task_id: str,
    *,
    reward: float | None = 1.0,
    terminated: bool = True,
    termination_reason: str | None = "model_done",
    tau_messages: list[dict] | None = None,
) -> WebGymTauTrajectory:
    return WebGymTauTrajectory(
        prompt_uid=f"tau_full_{task_id}",
        task_id=task_id,
        instruction=f"Instruction for {task_id}",
        request_id=123,
        tau_messages=tau_messages
        or [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": f"Instruction for {task_id}"},
            {"role": "assistant", "content": "", "reasoning_content": "Done.", "tool_calls": []},
        ],
        reward=reward,
        terminated=terminated,
        termination_reason=termination_reason,
    )


def test_load_task_ids_from_rl_parquet_preserves_order_and_requires_task_id(tmp_path):
    parquet_path = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {"extra_info": {"task_id": "task_a"}},
            {"extra_info": {"tools_kwargs": {"web_osgym": {"create_kwargs": {"task_id": "task_b"}}}}},
        ]
    ).to_parquet(parquet_path)

    assert load_task_ids_from_rl_parquet(parquet_path) == ["task_a", "task_b"]


def test_load_tasks_by_id_from_task_file_uses_rl_order_and_fails_closed_on_missing_or_duplicate(tmp_path):
    task_file = tmp_path / "tasks.jsonl"
    task_file.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "task_b", "instruction": "B", "complexity": 2}),
                json.dumps({"task_id": "task_a", "instruction": "A", "complexity": 1}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert [task["task_id"] for task in load_tasks_by_id_from_task_file(task_file, ["task_a", "task_b"])] == [
        "task_a",
        "task_b",
    ]

    try:
        load_tasks_by_id_from_task_file(task_file, ["task_missing"])
    except ValueError as exc:
        assert "task ids not found" in str(exc)
    else:
        raise AssertionError("missing task_id should fail closed")

    task_file.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "task_a", "instruction": "A"}),
                json.dumps({"task_id": "task_a", "instruction": "A duplicate"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        load_tasks_by_id_from_task_file(task_file, ["task_a"])
    except ValueError as exc:
        assert "duplicate task_id" in str(exc)
    else:
        raise AssertionError("duplicate task_id should fail closed")


def test_is_strict_accepted_task_output_requires_successful_materialized_jsonl(tmp_path):
    task_dir = tmp_path / "task_a"
    task_dir.mkdir()
    assert not is_strict_accepted_task_output(task_dir, "task_a")

    (task_dir / "tau_trajectories.jsonl").write_text("{bad json}\n", encoding="utf-8")
    assert not is_strict_accepted_task_output(task_dir, "task_a")

    (task_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_a", reward=0.0).model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert not is_strict_accepted_task_output(task_dir, "task_a")

    (task_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_a", terminated=False, termination_reason=None).model_dump(), ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    assert not is_strict_accepted_task_output(task_dir, "task_a")

    (task_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_a", tau_messages=[{"role": "user", "content": "no assistant"}]).model_dump(), ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    assert not is_strict_accepted_task_output(task_dir, "task_a")

    (task_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_a").model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    assert is_strict_accepted_task_output(task_dir, "task_a")
    assert is_completed_task_output(task_dir, "task_a")
    assert not is_strict_accepted_task_output(task_dir, "other_task")


def test_bulk_collection_retries_existing_reward_zero_outputs(tmp_path):
    output_dir = tmp_path / "bulk"
    reward_zero_dir = output_dir / "task_retry"
    reward_zero_dir.mkdir(parents=True)
    (reward_zero_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_retry", reward=0.0).model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    called = []

    def collect_one(task, task_output_dir):
        called.append(task["task_id"])
        return _trajectory(task["task_id"])

    results = run_bulk_tau_collection(
        BulkTauCollectionConfig(output_dir=output_dir, parallelism=1, prompt_uid_prefix="tau_full"),
        tasks=[{"task_id": "task_retry", "instruction": "retry reward zero"}],
        collect_one_task=collect_one,
    )

    assert called == ["task_retry"]
    assert [result.status for result in results] == ["succeeded"]
    assert is_strict_accepted_task_output(reward_zero_dir, "task_retry")


def test_select_task_ids_for_collection_defaults_to_non_accepted_only(tmp_path):
    output_dir = tmp_path / "bulk"
    accepted_dir = output_dir / "task_accepted"
    reward_zero_dir = output_dir / "task_reward_zero"
    accepted_dir.mkdir(parents=True)
    reward_zero_dir.mkdir(parents=True)
    (accepted_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_accepted").model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (reward_zero_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_reward_zero", reward=0.0).model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    selected = select_task_ids_for_collection(
        ["task_accepted", "task_reward_zero", "task_missing"],
        output_dir=output_dir,
        force_regenerate_all=False,
    )

    assert selected == ["task_reward_zero", "task_missing"]


def test_select_task_ids_for_collection_force_regenerate_all_keeps_accepted_outputs(tmp_path):
    output_dir = tmp_path / "bulk"
    accepted_dir = output_dir / "task_accepted"
    accepted_dir.mkdir(parents=True)
    (accepted_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_accepted").model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    selected = select_task_ids_for_collection(
        ["task_accepted", "task_missing"],
        output_dir=output_dir,
        force_regenerate_all=True,
    )

    assert selected == ["task_accepted", "task_missing"]


def test_bulk_collection_skips_completed_tasks_preserves_failures_and_continues(tmp_path):
    output_dir = tmp_path / "bulk"
    completed_dir = output_dir / "task_done"
    completed_dir.mkdir(parents=True)
    (completed_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_done").model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    called = []

    def collect_one(task, task_output_dir):
        called.append(task["task_id"])
        if task["task_id"] == "task_fail":
            raise RuntimeError("synthetic collection failure")
        return _trajectory(task["task_id"])

    results = run_bulk_tau_collection(
        BulkTauCollectionConfig(output_dir=output_dir, parallelism=1, prompt_uid_prefix="tau_full"),
        tasks=[
            {"task_id": "task_done", "instruction": "already complete"},
            {"task_id": "task_fail", "instruction": "will fail"},
            {"task_id": "task_ok", "instruction": "will pass"},
        ],
        collect_one_task=collect_one,
    )

    assert [result.task_id for result in results] == ["task_done", "task_fail", "task_ok"]
    assert [result.status for result in results] == ["skipped", "failed", "succeeded"]
    assert called == ["task_fail", "task_ok"]
    assert is_completed_task_output(output_dir / "task_ok", "task_ok")
    assert not is_completed_task_output(output_dir / "task_fail", "task_fail")
    assert json.loads((output_dir / "task_ok" / "status.json").read_text(encoding="utf-8"))["status"] == "succeeded"

    failed_status = json.loads((output_dir / "task_fail" / "status.json").read_text(encoding="utf-8"))
    assert failed_status["status"] == "failed"
    assert failed_status["error_type"] == "RuntimeError"
    assert "synthetic collection failure" in failed_status["error"]

    manifest_lines = (output_dir / "bulk_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    manifest = [json.loads(line) for line in manifest_lines]
    assert {row["task_id"]: row["status"] for row in manifest} == {
        "task_done": "skipped",
        "task_fail": "failed",
        "task_ok": "succeeded",
    }
    summary = json.loads((output_dir / "bulk_summary.json").read_text(encoding="utf-8"))
    assert summary["counts"] == {"failed": 1, "skipped": 1, "succeeded": 1}


def test_bulk_collection_runs_tasks_in_parallel(tmp_path):
    active = 0
    max_active = 0
    lock = threading.Lock()

    def collect_one(task, task_output_dir):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return _trajectory(task["task_id"])

    results = run_bulk_tau_collection(
        BulkTauCollectionConfig(output_dir=tmp_path / "parallel", parallelism=2, prompt_uid_prefix="tau_full"),
        tasks=[{"task_id": f"task_{idx}", "instruction": "do it"} for idx in range(4)],
        collect_one_task=collect_one,
    )

    assert [result.status for result in results] == ["succeeded"] * 4
    assert max_active == 2


def test_build_collect_one_task_passes_teacher_timeout(monkeypatch, tmp_path):
    captured = {}

    class _FakeTeacherClient:
        def __init__(self, **kwargs):
            captured["teacher_kwargs"] = kwargs

    class _FakeWebGymClient:
        def __init__(self, **kwargs):
            captured["webgym_kwargs"] = kwargs

    class _FakeCollector:
        def __init__(self, **kwargs):
            captured["collector_kwargs"] = kwargs

        def collect_task_sync(self, **kwargs):
            captured["collect_kwargs"] = kwargs
            return _trajectory(kwargs["task_id"])

    monkeypatch.setattr("WebOSWorld.tau.bulk_collect.TauTeacherClient", _FakeTeacherClient)
    monkeypatch.setattr("WebOSWorld.tau.bulk_collect.WebOsGymClient", _FakeWebGymClient)
    monkeypatch.setattr("WebOSWorld.tau.bulk_collect.WebGymTauCollector", _FakeCollector)

    collect_one = build_collect_one_task(
        provider="sglang",
        api_key="EMPTY",
        base_url="http://127.0.0.1:30000/v1",
        model="nvidia/Qwen3.5-397B-A17B-NVFP4",
        teacher_timeout=1800.0,
        webgym_base_url="http://127.0.0.1:18000",
        system_prompt="system",
        tool_schemas=[],
        teacher_guidance="guidance",
        max_turns=36,
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
        include_a11y=False,
        prompt_uid_prefix="tau_full",
    )

    result = collect_one({"task_id": "task_timeout", "instruction": "do it"}, tmp_path / "task_timeout")

    assert result.task_id == "task_timeout"
    assert captured["teacher_kwargs"]["timeout"] == 1800.0
    assert captured["teacher_kwargs"]["provider"] == "sglang"
    assert captured["teacher_kwargs"]["api_key"] == "EMPTY"
    assert captured["collector_kwargs"]["qwen_client"].__class__ is _FakeTeacherClient
    assert captured["collector_kwargs"]["max_turns"] == 36
    assert captured["collector_kwargs"]["temperature"] == 0.6
    assert captured["collector_kwargs"]["top_p"] == 0.95
    assert captured["collector_kwargs"]["max_tokens"] == 8192
    assert captured["collect_kwargs"]["prompt_uid"] == "tau_full_task_timeout"


def test_load_strict_accepted_task_ids_and_build_missing_tau_rl_parquet(tmp_path):
    tau_root = tmp_path / "max_tau"
    accepted_dir = tau_root / "task_accepted"
    rejected_dir = tau_root / "task_rejected"
    accepted_dir.mkdir(parents=True)
    rejected_dir.mkdir(parents=True)
    (accepted_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_accepted").model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (rejected_dir / "tau_trajectories.jsonl").write_text(
        json.dumps(_trajectory("task_rejected", reward=0.0).model_dump(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    assert load_strict_accepted_task_ids_from_tau_roots([tau_root]) == {"task_accepted"}

    source_parquet = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {"prompt_uid": "p0", "extra_info": {"task_id": "task_accepted"}, "value": 0},
            {"prompt_uid": "p1", "extra_info": {"task_id": "task_rejected"}, "value": 1},
            {"prompt_uid": "p2", "extra_info": {"task_id": "task_missing"}, "value": 2},
        ]
    ).to_parquet(source_parquet)
    output_parquet = tmp_path / "missing_tau" / "train.parquet"

    summary = build_missing_tau_rl_parquet(
        source_parquet=source_parquet,
        output_parquet=output_parquet,
        accepted_tau_roots=[tau_root],
    )

    filtered = pd.read_parquet(output_parquet)
    assert summary == {
        "source_rows": 3,
        "accepted_task_ids": 1,
        "written_rows": 2,
        "output_parquet": str(output_parquet),
    }
    assert filtered["value"].tolist() == [1, 2]
    assert load_task_ids_from_rl_parquet(output_parquet) == ["task_rejected", "task_missing"]
