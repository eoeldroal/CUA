#!/usr/bin/env python3
"""Summarize FullyAsyncTrainer metric lines from HPT nohup logs."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(-?\d+(?:\.\d+)?)\b")
METRIC_RE = re.compile(r"([^:\s]+):(-?(?:\d+(?:\.\d*)?|\.\d+|nan|inf|-inf)(?:[eE][+-]?\d+)?)")

KEY_FIELDS = (
    "timing_s/step",
    "timing_s/gen",
    "fully_async/trainer/idle_ratio",
    "fully_async/processing_time/avg",
    "fully_async/processing_time/max",
    "fully_async/processing_time/tp50",
    "fully_async/processing_time/tp99",
    "fully_async/monitor/active_tasks_size",
    "fully_async/monitor/queue/pending_queue_size",
    "fully_async/monitor/queue/mq_queue_size",
    "fully_async/monitor/hpt/stranded_completed_attempts",
    "fully_async/partial/partial_ratio",
    "fully_async/partial/total_partial_num",
    "response_length/mean",
    "response_length/max",
    "response_length/clip_ratio",
    "num_turns/mean",
    "num_turns/max",
    "timing_s/agent_loop/tool_calls/mean",
    "timing_s/agent_loop/tool_calls/max",
    "perf/throughput",
)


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
        "min": min(values) if values else None,
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p99": _percentile(values, 0.99),
        "max": max(values) if values else None,
    }


def _parse_float(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _iter_metric_records(path: Path):
    for raw_line in path.read_text(errors="replace").splitlines():
        line = ANSI_RE.sub("", raw_line)
        if "FullyAsyncTrainer" not in line or "training/global_step" not in line:
            continue
        step_match = STEP_RE.search(line)
        if not step_match:
            continue
        step = _parse_float(step_match.group(1))
        if step is None:
            continue
        metrics: dict[str, float] = {}
        for key, raw_value in METRIC_RE.findall(line):
            value = _parse_float(raw_value)
            if value is None:
                continue
            metrics[key] = value
        yield step, metrics


def summarize_hpt_trainer_metrics(path: Path) -> dict[str, Any]:
    path = Path(path)
    steps: list[float] = []
    fields: dict[str, list[float]] = defaultdict(list)

    for step, metrics in _iter_metric_records(path):
        steps.append(step)
        for key, value in metrics.items():
            fields[key].append(value)

    return {
        "path": str(path),
        "metric_lines": len(steps),
        "step": _stats(steps),
        "fields": {key: _stats(values) for key, values in sorted(fields.items())},
    }


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def _print_stats(name: str, stats: dict[str, Any]) -> None:
    print(
        f"{name}: count={stats['count']} min={_fmt(stats['min'])} "
        f"p50={_fmt(stats['p50'])} p90={_fmt(stats['p90'])} "
        f"p99={_fmt(stats['p99'])} max={_fmt(stats['max'])}"
    )


def print_summary(summary: dict[str, Any]) -> None:
    print("=== HPT trainer metric summary ===")
    print(f"path={summary['path']}")
    print(f"metric_lines={summary['metric_lines']}")
    _print_stats("step", summary["step"])
    fields: dict[str, Any] = summary["fields"]
    for name in KEY_FIELDS:
        if name in fields:
            _print_stats(name, fields[name])
    remaining = sorted(set(fields) - set(KEY_FIELDS))
    if remaining:
        print("other_fields:")
        for name in remaining:
            print(f"  {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()
    summary = summarize_hpt_trainer_metrics(args.path)
    if args.json:
        print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    else:
        print_summary(summary)


if __name__ == "__main__":
    main()
