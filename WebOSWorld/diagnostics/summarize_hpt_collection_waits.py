#!/usr/bin/env python3
"""Summarize FullyAsyncTrainer rollout collection wait lines."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
COLLECTION_RE = re.compile(
    r"Loop collection completed:\s+"
    r"(?P<completed>\d+)/(?P<required>\d+)\s+samples,\s+"
    r"total wait time:\s+(?P<wait>-?\d+(?:\.\d+)?)\s+seconds\.\s+"
    r"mq_len:\s+(?P<mq_len>-?\d+(?:\.\d+)?)"
)
TRAINER_PREFIX_RE = re.compile(r"\(FullyAsyncTrainer pid=\d+\)")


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


def _iter_collection_records(path: Path):
    for raw_line in path.read_text(errors="replace").splitlines():
        line = ANSI_RE.sub("", raw_line)
        if not TRAINER_PREFIX_RE.search(line) or "Loop collection completed" not in line:
            continue
        match = COLLECTION_RE.search(line)
        if not match:
            continue
        completed = float(match.group("completed"))
        required = float(match.group("required"))
        yield {
            "completed_samples": completed,
            "required_samples": required,
            "completion_fraction": completed / required if required else 0.0,
            "wait_seconds": float(match.group("wait")),
            "mq_len": float(match.group("mq_len")),
        }


def summarize_hpt_collection_waits(path: Path) -> dict[str, Any]:
    path = Path(path)
    rows = list(_iter_collection_records(path))
    return {
        "path": str(path),
        "collection_lines": len(rows),
        "completed_samples": _stats([row["completed_samples"] for row in rows]),
        "required_samples": _stats([row["required_samples"] for row in rows]),
        "completion_fraction": _stats([row["completion_fraction"] for row in rows]),
        "wait_seconds": _stats([row["wait_seconds"] for row in rows]),
        "mq_len": _stats([row["mq_len"] for row in rows]),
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
    print("=== HPT trainer collection wait summary ===")
    print(f"path={summary['path']}")
    print(f"collection_lines={summary['collection_lines']}")
    for name in ("completed_samples", "required_samples", "completion_fraction", "wait_seconds", "mq_len"):
        _print_stats(name, summary[name])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()
    summary = summarize_hpt_collection_waits(args.path)
    if args.json:
        print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    else:
        print_summary(summary)


if __name__ == "__main__":
    main()
