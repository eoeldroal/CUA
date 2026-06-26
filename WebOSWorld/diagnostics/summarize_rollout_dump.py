#!/usr/bin/env python3
"""Summarize WebOSGym rollout dump generation metrics.

The trajectory dump is the most direct place to inspect per-assistant-turn
inputs and outputs: image count, response length, stop reason, partial rollout
resume count, and remote generation latency when available.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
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


def _numeric_stats(values: list[float], *, null_count: int = 0) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "null_count": int(null_count),
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p99": _percentile(values, 0.99),
        "max": max(values) if values else None,
    }


def _append_number(target: list[float], value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    target.append(float(value))
    return True


def iter_assistant_generations(root: Path):
    for path in sorted(root.rglob("trajectory.jsonl")):
        for raw_line in path.read_text(errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if record.get("event_type") != "assistant_turn":
                continue
            generation = record.get("generation")
            if isinstance(generation, dict):
                yield path, record, generation


def summarize_rollout_dump(root: Path) -> dict[str, Any]:
    root = Path(root)
    trajectory_files = list(root.rglob("trajectory.jsonl"))
    image_counts: list[float] = []
    response_tokens: list[float] = []
    prompt_tokens: list[float] = []
    remote_ms: list[float] = []
    remote_ms_null = 0
    remote_chunk_counts: list[float] = []
    partial_resume_counts: list[float] = []
    stop_reasons: Counter[str] = Counter()
    assistant_turns = 0

    for _, _, generation in iter_assistant_generations(root):
        assistant_turns += 1
        _append_number(image_counts, generation.get("image_count"))
        _append_number(response_tokens, generation.get("response_token_count"))
        _append_number(prompt_tokens, generation.get("prompt_token_count"))
        _append_number(remote_chunk_counts, generation.get("remote_generate_chunk_count"))
        _append_number(partial_resume_counts, generation.get("partial_rollout_resume_count"))
        remote_value = generation.get("remote_generate_ms")
        if remote_value is None:
            remote_ms_null += 1
        else:
            if not _append_number(remote_ms, remote_value):
                remote_ms_null += 1
        stop_reason = generation.get("stop_reason")
        stop_reasons[str(stop_reason)] += 1

    return {
        "root": str(root),
        "trajectory_files": len(trajectory_files),
        "assistant_turns": assistant_turns,
        "image_count": _numeric_stats(image_counts),
        "response_token_count": _numeric_stats(response_tokens),
        "prompt_token_count": _numeric_stats(prompt_tokens),
        "remote_generate_ms": _numeric_stats(remote_ms, null_count=remote_ms_null),
        "remote_generate_chunk_count": _numeric_stats(remote_chunk_counts),
        "partial_rollout_resume_count": _numeric_stats(partial_resume_counts),
        "stop_reasons": dict(stop_reasons),
    }


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def _print_stats(name: str, stats: dict[str, Any]) -> None:
    print(
        f"{name}: count={stats['count']} null={stats.get('null_count', 0)} "
        f"p50={_fmt(stats['p50'])} p90={_fmt(stats['p90'])} "
        f"p99={_fmt(stats['p99'])} max={_fmt(stats['max'])}"
    )


def print_summary(summary: dict[str, Any]) -> None:
    print("=== rollout dump generation summary ===")
    print(f"root={summary['root']}")
    print(f"trajectory_files={summary['trajectory_files']}")
    print(f"assistant_turns={summary['assistant_turns']}")
    for name in (
        "image_count",
        "response_token_count",
        "prompt_token_count",
        "remote_generate_ms",
        "remote_generate_chunk_count",
        "partial_rollout_resume_count",
    ):
        _print_stats(name, summary[name])
    print("stop_reasons:")
    for reason, count in Counter(summary["stop_reasons"]).most_common():
        print(f"  {reason}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()
    summary = summarize_rollout_dump(args.root)
    if args.json:
        print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    else:
        print_summary(summary)


if __name__ == "__main__":
    main()

