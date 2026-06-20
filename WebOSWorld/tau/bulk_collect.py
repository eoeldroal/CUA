"""Bulk tau* collection runner with task-level resume and failure isolation."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymClient
from verl.experimental.fully_async_policy.hpt_payload import HptSftPayload
from WebOSWorld.tau.tau_collect import (
    TEACHER_GUIDANCE_BY_ID,
    WebGymTauCollector,
    WebGymTauTrajectory,
    load_tool_schemas,
    write_trajectory_outputs,
)
from WebOSWorld.tau.teacher_client import (
    TauTeacherClient,
    default_base_url_for_provider,
    default_model_for_provider,
    resolve_qwen_tau_api_key,
)


CollectOneTask = Callable[[dict[str, Any], Path], WebGymTauTrajectory]
TaskStatus = Literal["skipped", "succeeded", "failed"]


class BulkTauCollectionConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    output_dir: Path
    parallelism: int = Field(default=1, ge=1)
    prompt_uid_prefix: str = "tau_full"
    skip_completed: bool = True
    manifest_filename: str = "bulk_manifest.jsonl"
    summary_filename: str = "bulk_summary.json"

    @field_validator("prompt_uid_prefix")
    @classmethod
    def _require_prefix(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt_uid_prefix must not be empty")
        return value


class BulkTauTaskResult(BaseModel):
    task_id: str
    status: TaskStatus
    output_dir: str
    duration_sec: float
    reward: float | None = None
    terminated: bool | None = None
    termination_reason: str | None = None
    error_type: str | None = None
    error: str | None = None


def _extract_task_id_from_extra_info(extra_info: Any) -> str | None:
    if not isinstance(extra_info, dict):
        return None
    direct = extra_info.get("task_id")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    try:
        nested = extra_info["tools_kwargs"]["web_osgym"]["create_kwargs"]["task_id"]
    except Exception:
        return None
    return nested.strip() if isinstance(nested, str) and nested.strip() else None


def _require_unique_task_ids(task_ids: list[str], *, source: str) -> None:
    counts = Counter(task_ids)
    duplicates = sorted(task_id for task_id, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate task_id values in {source}: {duplicates[:10]}")


def load_task_ids_from_rl_parquet(parquet_path: str | Path) -> list[str]:
    df = pd.read_parquet(parquet_path)
    task_ids: list[str] = []
    for row_index, extra_info in enumerate(df["extra_info"].tolist()):
        task_id = _extract_task_id_from_extra_info(extra_info)
        if task_id is None:
            raise ValueError(f"missing task_id in RL parquet row {row_index}")
        task_ids.append(task_id)
    _require_unique_task_ids(task_ids, source=str(parquet_path))
    return task_ids


def _task_ids_from_rl_dataframe(dataframe: pd.DataFrame, *, source: str) -> list[str]:
    if "extra_info" not in dataframe.columns:
        raise ValueError(f"{source} is missing required column: extra_info")
    task_ids: list[str] = []
    for row_index, extra_info in enumerate(dataframe["extra_info"].tolist()):
        task_id = _extract_task_id_from_extra_info(extra_info)
        if task_id is None:
            raise ValueError(f"missing task_id in RL parquet row {row_index}")
        task_ids.append(task_id)
    _require_unique_task_ids(task_ids, source=source)
    return task_ids


def load_tasks_by_id_from_task_file(task_file: str | Path, task_ids: list[str]) -> list[dict[str, Any]]:
    _require_unique_task_ids(task_ids, source="requested task ids")
    by_id: dict[str, dict[str, Any]] = {}
    with Path(task_file).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row.get("task_id")
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError(f"missing task_id in task file line {line_number}")
            task_id = task_id.strip()
            if task_id in by_id:
                raise ValueError(f"duplicate task_id in {task_file}: {task_id}")
            by_id[task_id] = row

    missing = [task_id for task_id in task_ids if task_id not in by_id]
    if missing:
        raise ValueError(f"task ids not found in {task_file}: {missing[:10]}")
    return [by_id[task_id] for task_id in task_ids]


def select_task_ids_for_collection(
    task_ids: list[str],
    *,
    output_dir: str | Path,
    force_regenerate_all: bool = False,
) -> list[str]:
    if force_regenerate_all:
        return list(task_ids)
    output_dir = Path(output_dir)
    return [task_id for task_id in task_ids if not is_completed_task_output(output_dir / task_id, task_id)]


def _load_single_tau_trajectory(task_dir: str | Path) -> WebGymTauTrajectory | None:
    jsonl_path = Path(task_dir) / "tau_trajectories.jsonl"
    if not jsonl_path.exists():
        return None
    try:
        lines = [line for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) != 1:
            return None
        return WebGymTauTrajectory.model_validate(json.loads(lines[0]))
    except Exception:
        return None


def is_strict_accepted_tau_trajectory(trajectory: WebGymTauTrajectory, *, task_id: str) -> bool:
    if trajectory.task_id != task_id:
        return False
    if trajectory.reward != 1.0:
        return False
    if trajectory.terminated is not True:
        return False
    if trajectory.termination_reason != "model_done":
        return False
    try:
        HptSftPayload.model_validate({"prompt_uid": trajectory.prompt_uid, "messages": trajectory.tau_messages})
    except Exception:
        return False
    return True


def is_strict_accepted_task_output(task_dir: str | Path, task_id: str) -> bool:
    trajectory = _load_single_tau_trajectory(task_dir)
    if trajectory is None:
        return False
    return is_strict_accepted_tau_trajectory(trajectory, task_id=task_id)


def load_strict_accepted_task_ids_from_tau_roots(tau_roots: list[str | Path]) -> set[str]:
    accepted: set[str] = set()
    for root in tau_roots:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"accepted tau root does not exist: {root_path}")
        for jsonl_path in sorted(root_path.glob("*/tau_trajectories.jsonl")):
            task_id = jsonl_path.parent.name
            if is_strict_accepted_task_output(jsonl_path.parent, task_id):
                accepted.add(task_id)
    return accepted


def build_missing_tau_rl_parquet(
    *,
    source_parquet: str | Path,
    output_parquet: str | Path,
    accepted_tau_roots: list[str | Path],
) -> dict[str, Any]:
    source_parquet = Path(source_parquet)
    output_parquet = Path(output_parquet)
    dataframe = pd.read_parquet(source_parquet)
    task_ids = _task_ids_from_rl_dataframe(dataframe, source=str(source_parquet))
    accepted_task_ids = load_strict_accepted_task_ids_from_tau_roots(accepted_tau_roots)
    keep_mask = [task_id not in accepted_task_ids for task_id in task_ids]
    filtered = dataframe.loc[keep_mask].reset_index(drop=True)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(output_parquet, index=False)
    return {
        "source_rows": int(len(dataframe)),
        "accepted_task_ids": int(len(accepted_task_ids)),
        "written_rows": int(len(filtered)),
        "output_parquet": str(output_parquet),
    }


def _task_output_dir(output_dir: Path, task_id: str) -> Path:
    return output_dir / task_id


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def is_completed_task_output(task_dir: str | Path, task_id: str) -> bool:
    return is_strict_accepted_task_output(task_dir, task_id)


def _success_result(task_id: str, task_dir: Path, trajectory: WebGymTauTrajectory, duration_sec: float) -> BulkTauTaskResult:
    return BulkTauTaskResult(
        task_id=task_id,
        status="succeeded",
        output_dir=str(task_dir),
        duration_sec=duration_sec,
        reward=trajectory.reward,
        terminated=trajectory.terminated,
        termination_reason=trajectory.termination_reason,
    )


def _write_result_status(task_dir: Path, result: BulkTauTaskResult) -> None:
    _write_json(task_dir / "status.json", result.model_dump(mode="json", exclude_none=True))


def run_bulk_tau_collection(
    config: BulkTauCollectionConfig,
    *,
    tasks: list[dict[str, Any]],
    collect_one_task: CollectOneTask,
) -> list[BulkTauTaskResult]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output_dir / config.manifest_filename
    manifest_lock = Lock()
    results: list[BulkTauTaskResult | None] = [None] * len(tasks)

    def append_manifest(result: BulkTauTaskResult) -> None:
        with manifest_lock:
            with manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result.model_dump(mode="json", exclude_none=True), ensure_ascii=False) + "\n")

    def run_one(index: int, task: dict[str, Any]) -> tuple[int, BulkTauTaskResult]:
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"task at index {index} is missing a non-empty task_id")
        task_id = task_id.strip()
        task_dir = _task_output_dir(config.output_dir, task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()

        if config.skip_completed and is_completed_task_output(task_dir, task_id):
            result = BulkTauTaskResult(
                task_id=task_id,
                status="skipped",
                output_dir=str(task_dir),
                duration_sec=time.monotonic() - start,
            )
            _write_result_status(task_dir, result)
            append_manifest(result)
            return index, result

        try:
            trajectory = collect_one_task(task, task_dir)
            if trajectory.task_id != task_id:
                raise ValueError(f"collector returned task_id={trajectory.task_id!r}, expected {task_id!r}")
            write_trajectory_outputs([trajectory], task_dir)
            result = _success_result(task_id, task_dir, trajectory, time.monotonic() - start)
            _write_result_status(task_dir, result)
        except Exception as exc:
            (task_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            result = BulkTauTaskResult(
                task_id=task_id,
                status="failed",
                output_dir=str(task_dir),
                duration_sec=time.monotonic() - start,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            _write_result_status(task_dir, result)

        append_manifest(result)
        return index, result

    with ThreadPoolExecutor(max_workers=config.parallelism) as executor:
        future_to_index = {executor.submit(run_one, index, task): index for index, task in enumerate(tasks)}
        for future in as_completed(future_to_index):
            index, result = future.result()
            results[index] = result

    finalized = [result for result in results if result is not None]
    counts = Counter(result.status for result in finalized)
    summary = {
        "total": len(finalized),
        "counts": {status: counts.get(status, 0) for status in ("failed", "skipped", "succeeded")},
        "results": [result.model_dump(mode="json", exclude_none=True) for result in finalized],
    }
    _write_json(config.output_dir / config.summary_filename, summary)
    return finalized


def build_collect_one_task(
    *,
    provider: str,
    api_key: str,
    base_url: str,
    model: str,
    teacher_timeout: float,
    webgym_base_url: str,
    system_prompt: str,
    tool_schemas: list[dict[str, Any]],
    teacher_guidance: str | None,
    max_turns: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    include_a11y: bool,
    prompt_uid_prefix: str,
) -> CollectOneTask:
    def collect_one(task: dict[str, Any], task_output_dir: Path) -> WebGymTauTrajectory:
        qwen_client = TauTeacherClient(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=teacher_timeout,
        )
        webgym_client = WebOsGymClient(base_url=webgym_base_url, timeout=90.0)
        collector = WebGymTauCollector(
            qwen_client=qwen_client,
            webgym_client=webgym_client,
            system_prompt=system_prompt,
            tool_schemas=tool_schemas,
            teacher_guidance=teacher_guidance,
            max_turns=max_turns,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            include_a11y=include_a11y,
            output_dir=task_output_dir,
        )
        task_id = str(task["task_id"])
        instruction = str(task["instruction"])
        return collector.collect_task_sync(
            prompt_uid=f"{prompt_uid_prefix}_{task_id}",
            task_id=task_id,
            instruction=instruction,
            request_id=int(time.time_ns() % 1_000_000_000),
        )

    return collect_one


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk collect WebOSGym tau* trajectories with resume support.")
    parser.add_argument("--provider", choices=["dashscope", "sglang"], default="sglang")
    parser.add_argument("--env-file", default="/NHNHOME/OSWorld/.env")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--webgym-base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--rl-parquet", default="/NHNHOME/OSWorld/data/webgym_rl/train.parquet")
    parser.add_argument(
        "--task-file",
        default="/NHNHOME/OSWorld/surfgym/packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--prompt-uid-prefix", default="tau_full")
    parser.add_argument(
        "--teacher-timeout",
        type=float,
        default=120.0,
        help="OpenAI-compatible teacher request timeout in seconds.",
    )
    parser.add_argument(
        "--tool-config",
        default="/NHNHOME/OSWorld/WebOSWorld/config/tool_config/webgym_rl_tool_config.yaml",
    )
    parser.add_argument(
        "--system-prompt-path",
        default="/NHNHOME/OSWorld/WebOSWorld/webgym_rl/system_prompt_webgym_rl_action_named.txt",
    )
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--include-a11y", action="store_true")
    parser.add_argument(
        "--force-regenerate-all",
        action="store_true",
        help="Regenerate every requested task, including strict accepted tau* outputs.",
    )
    parser.add_argument(
        "--no-skip-completed",
        action="store_true",
        help="Deprecated alias for --force-regenerate-all.",
    )
    parser.add_argument(
        "--teacher-guidance-id",
        choices=sorted(TEACHER_GUIDANCE_BY_ID),
        default=None,
    )
    args = parser.parse_args()

    provider = args.provider
    api_key = resolve_qwen_tau_api_key(provider=provider, api_key=args.api_key, env_file=args.env_file)
    base_url = args.base_url or default_base_url_for_provider(provider)
    model = args.model or default_model_for_provider(provider)
    force_regenerate_all = args.force_regenerate_all or args.no_skip_completed
    task_ids = load_task_ids_from_rl_parquet(args.rl_parquet)
    task_ids = select_task_ids_for_collection(
        task_ids,
        output_dir=args.output_dir,
        force_regenerate_all=force_regenerate_all,
    )
    tasks = load_tasks_by_id_from_task_file(args.task_file, task_ids)
    config = BulkTauCollectionConfig(
        output_dir=Path(args.output_dir),
        parallelism=args.parallelism,
        prompt_uid_prefix=args.prompt_uid_prefix,
        skip_completed=not force_regenerate_all,
    )
    collect_one = build_collect_one_task(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        teacher_timeout=args.teacher_timeout,
        webgym_base_url=args.webgym_base_url,
        system_prompt=Path(args.system_prompt_path).read_text(encoding="utf-8"),
        tool_schemas=load_tool_schemas(args.tool_config),
        teacher_guidance=TEACHER_GUIDANCE_BY_ID.get(args.teacher_guidance_id),
        max_turns=args.max_turns,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        include_a11y=args.include_a11y,
        prompt_uid_prefix=args.prompt_uid_prefix,
    )
    results = run_bulk_tau_collection(config, tasks=tasks, collect_one_task=collect_one)
    counts = Counter(result.status for result in results)
    print(
        json.dumps(
            {
                "output_dir": str(config.output_dir),
                "total": len(results),
                "counts": {status: counts.get(status, 0) for status in ("failed", "skipped", "succeeded")},
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
