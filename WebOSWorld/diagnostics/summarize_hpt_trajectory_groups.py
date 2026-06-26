#!/usr/bin/env python3
"""Summarize HPT trajectory-attempt groups from WebOSGym summary dumps."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def _stats(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p99": _percentile(values, 0.99),
        "max": max(values) if values else None,
    }


def _append_number(target: list[float], value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    target.append(float(value))


def _iter_summaries(root: Path):
    for path in sorted(root.rglob("summary.json")):
        try:
            record = json.loads(path.read_text(errors="replace"))
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        rel = path.relative_to(root)
        step_dir = rel.parts[0] if rel.parts else ""
        yield path, step_dir, record


def summarize_hpt_trajectory_groups(root: Path) -> dict[str, Any]:
    root = Path(root)
    summaries: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    termination_counts: Counter[str] = Counter()
    reward_counts: Counter[str] = Counter()
    num_turns: list[float] = []
    executed_actions: list[float] = []
    attempted_tool_calls: list[float] = []
    valid_tool_calls: list[float] = []

    for _, step_dir, record in _iter_summaries(root):
        summaries.append(record)
        task_id = str(record.get("task_id"))
        sample_uid = str(record.get("sample_uid"))
        groups[(step_dir, task_id, sample_uid)].append(record)
        termination_counts[str(record.get("termination_reason"))] += 1
        reward_counts[str(record.get("reward_score"))] += 1
        _append_number(num_turns, record.get("num_turns"))
        _append_number(executed_actions, record.get("executed_action_count"))
        _append_number(attempted_tool_calls, record.get("attempted_tool_call_count"))
        _append_number(valid_tool_calls, record.get("valid_tool_call_count"))

    group_sizes: Counter[int] = Counter()
    group_turn_gaps: list[float] = []
    group_max_turns: list[float] = []
    group_min_turns: list[float] = []
    tool_budget_exhausted_groups = 0

    for attempts in groups.values():
        group_sizes[len(attempts)] += 1
        turns = [float(row["num_turns"]) for row in attempts if isinstance(row.get("num_turns"), (int, float))]
        if turns:
            group_turn_gaps.append(max(turns) - min(turns))
            group_max_turns.append(max(turns))
            group_min_turns.append(min(turns))
        if any(row.get("termination_reason") == "tool_response_budget_exhausted" for row in attempts):
            tool_budget_exhausted_groups += 1

    return {
        "root": str(root),
        "summary_files": len(summaries),
        "groups": len(groups),
        "group_size_counts": dict(sorted(group_sizes.items())),
        "termination_counts": dict(termination_counts),
        "reward_counts": dict(reward_counts),
        "num_turns": _stats(num_turns),
        "executed_action_count": _stats(executed_actions),
        "attempted_tool_call_count": _stats(attempted_tool_calls),
        "valid_tool_call_count": _stats(valid_tool_calls),
        "group_turn_gap": _stats(group_turn_gaps),
        "group_max_turns": _stats(group_max_turns),
        "group_min_turns": _stats(group_min_turns),
        "tool_budget_exhausted_groups": tool_budget_exhausted_groups,
    }


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def _print_stats(name: str, stats: dict[str, Any]) -> None:
    print(
        f"{name}: count={stats['count']} p50={_fmt(stats['p50'])} "
        f"p90={_fmt(stats['p90'])} p99={_fmt(stats['p99'])} max={_fmt(stats['max'])}"
    )


def _print_counter(name: str, values: dict[Any, int]) -> None:
    print(f"{name}:")
    for key, count in Counter(values).most_common():
        print(f"  {key}: {count}")


def print_summary(summary: dict[str, Any]) -> None:
    print("=== HPT trajectory group summary ===")
    print(f"root={summary['root']}")
    print(f"summary_files={summary['summary_files']}")
    print(f"groups={summary['groups']}")
    _print_counter("group_size_counts", summary["group_size_counts"])
    _print_counter("termination_counts", summary["termination_counts"])
    _print_counter("reward_counts", summary["reward_counts"])
    for name in (
        "num_turns",
        "executed_action_count",
        "attempted_tool_call_count",
        "valid_tool_call_count",
        "group_turn_gap",
        "group_max_turns",
        "group_min_turns",
    ):
        _print_stats(name, summary[name])
    print(f"tool_budget_exhausted_groups={summary['tool_budget_exhausted_groups']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()
    summary = summarize_hpt_trajectory_groups(args.root)
    if args.json:
        print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    else:
        print_summary(summary)


if __name__ == "__main__":
    main()
