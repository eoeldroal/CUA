"""Bulk advisor-distilled tau* collection.

This entry point is separate from ``bulk_collect.py`` so the Qwen-only
collection path remains simple and unchanged.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymClient
from WebOSWorld.tau.advisor_client import (
    DEFAULT_ANTHROPIC_ADVISOR_MODEL,
    AnthropicAdvisorClient,
    load_anthropic_api_key,
)
from WebOSWorld.tau.advisor_collect import AdvisorDistilledTauCollector, AdvisorDistilledTauResult
from WebOSWorld.tau.bulk_collect import (
    BulkTauCollectionConfig,
    CollectOneTask,
    load_task_ids_from_rl_parquet,
    load_tasks_by_id_from_task_file,
    run_bulk_tau_collection,
    select_task_ids_for_collection,
)
from WebOSWorld.tau.tau_collect import TEACHER_GUIDANCE_BY_ID, WebGymTauTrajectory, load_tool_schemas
from WebOSWorld.tau.teacher_client import (
    TauTeacherClient,
    default_base_url_for_provider,
    default_model_for_provider,
    resolve_qwen_tau_api_key,
)


def write_advisor_trace_outputs(result: AdvisorDistilledTauResult, output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trace_path = output_path / "advisor_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as handle:
        for trace in result.advisor_traces:
            handle.write(json.dumps(trace.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return trace_path


def build_advisor_collect_one_task(
    *,
    qwen_provider: str,
    qwen_api_key: str,
    qwen_base_url: str,
    qwen_model: str,
    qwen_timeout: float,
    advisor_api_key: str,
    advisor_model: str,
    advisor_timeout: float,
    advisor_max_tokens: int,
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
    advisor_first_turn: int,
    advisor_interval: int,
) -> CollectOneTask:
    def collect_one(task: dict[str, Any], task_output_dir: Path) -> WebGymTauTrajectory:
        qwen_client = TauTeacherClient(
            provider=qwen_provider,
            api_key=qwen_api_key,
            base_url=qwen_base_url,
            model=qwen_model,
            timeout=qwen_timeout,
        )
        advisor_client = AnthropicAdvisorClient(
            api_key=advisor_api_key,
            model=advisor_model,
            timeout=advisor_timeout,
            max_tokens=advisor_max_tokens,
        )
        webgym_client = WebOsGymClient(base_url=webgym_base_url, timeout=90.0)
        collector = AdvisorDistilledTauCollector(
            qwen_client=qwen_client,
            advisor_client=advisor_client,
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
            advisor_first_turn=advisor_first_turn,
            advisor_interval=advisor_interval,
        )
        task_id = str(task["task_id"])
        result = collector.collect_task_sync(
            prompt_uid=f"{prompt_uid_prefix}_{task_id}",
            task_id=task_id,
            instruction=str(task["instruction"]),
            request_id=int(time.time_ns() % 1_000_000_000),
        )
        write_advisor_trace_outputs(result, task_output_dir)
        return result.trajectory

    return collect_one


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk collect advisor-distilled WebOSGym tau* trajectories.")
    parser.add_argument("--qwen-provider", choices=["dashscope", "sglang"], default="dashscope")
    parser.add_argument("--qwen-env-file", default="/NHNHOME/OSWorld/.env")
    parser.add_argument("--qwen-api-key", default=None)
    parser.add_argument("--qwen-base-url", default=None)
    parser.add_argument("--qwen-model", default=None)
    parser.add_argument("--qwen-timeout", type=float, default=120.0)
    parser.add_argument("--anthropic-env-file", default="/NHNHOME/OSWorld/surfgym/.env")
    parser.add_argument("--anthropic-api-key", default=None)
    parser.add_argument("--advisor-model", default=DEFAULT_ANTHROPIC_ADVISOR_MODEL)
    parser.add_argument("--advisor-timeout", type=float, default=120.0)
    parser.add_argument("--advisor-max-tokens", type=int, default=8192)
    parser.add_argument("--webgym-base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--rl-parquet", default="/NHNHOME/OSWorld/data/webgym_rl/train.parquet")
    parser.add_argument(
        "--task-file",
        default="/NHNHOME/OSWorld/surfgym/packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--prompt-uid-prefix", default="advisor_tau")
    parser.add_argument(
        "--tool-config",
        default="/NHNHOME/OSWorld/WebOSWorld/config/tool_config/webgym_rl_tool_config.yaml",
    )
    parser.add_argument(
        "--system-prompt-path",
        default="/NHNHOME/OSWorld/WebOSWorld/webgym_rl/system_prompt_webgym_rl_action_named.txt",
    )
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--include-a11y", action="store_true")
    parser.add_argument("--advisor-first-turn", type=int, default=3)
    parser.add_argument("--advisor-interval", type=int, default=5)
    parser.add_argument(
        "--force-regenerate-all",
        action="store_true",
        help="Regenerate every requested task, including strict accepted tau* outputs.",
    )
    parser.add_argument(
        "--teacher-guidance-id",
        choices=sorted(TEACHER_GUIDANCE_BY_ID),
        default=None,
    )
    args = parser.parse_args()

    qwen_api_key = resolve_qwen_tau_api_key(
        provider=args.qwen_provider,
        api_key=args.qwen_api_key,
        env_file=args.qwen_env_file,
    )
    advisor_api_key = args.anthropic_api_key or load_anthropic_api_key(env_file=args.anthropic_env_file)
    qwen_base_url = args.qwen_base_url or default_base_url_for_provider(args.qwen_provider)
    qwen_model = args.qwen_model or default_model_for_provider(args.qwen_provider)
    task_ids = load_task_ids_from_rl_parquet(args.rl_parquet)
    task_ids = select_task_ids_for_collection(
        task_ids,
        output_dir=args.output_dir,
        force_regenerate_all=args.force_regenerate_all,
    )
    tasks = load_tasks_by_id_from_task_file(args.task_file, task_ids)
    config = BulkTauCollectionConfig(
        output_dir=Path(args.output_dir),
        parallelism=args.parallelism,
        prompt_uid_prefix=args.prompt_uid_prefix,
        skip_completed=not args.force_regenerate_all,
    )
    collect_one = build_advisor_collect_one_task(
        qwen_provider=args.qwen_provider,
        qwen_api_key=qwen_api_key,
        qwen_base_url=qwen_base_url,
        qwen_model=qwen_model,
        qwen_timeout=args.qwen_timeout,
        advisor_api_key=advisor_api_key,
        advisor_model=args.advisor_model,
        advisor_timeout=args.advisor_timeout,
        advisor_max_tokens=args.advisor_max_tokens,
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
        advisor_first_turn=args.advisor_first_turn,
        advisor_interval=args.advisor_interval,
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
