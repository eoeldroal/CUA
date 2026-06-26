#!/usr/bin/env python3
"""Analyze HPT rollout GPU idle windows against rollout phase traces.

This is an offline diagnostic tool. It joins a 1-second GPU utilization log with
an HPT nohup log and reports windows where all selected rollout GPUs are idle.
When the nohup log contains ``[ROLLOUT_TRACE]`` records, it also reports whether
those idle windows overlap prompt-build, WebOSGym action, or remote-generate
phases.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
LOG_TS_RE = re.compile(r"(20\d\d-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})")


@dataclass(frozen=True)
class GpuSample:
    ts: float
    util_by_gpu: dict[int, int]


@dataclass(frozen=True)
class IdleWindow:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class TraceEvent:
    ts: float
    stage: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class LogEvent:
    ts: float
    kind: str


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


def _stats(values: list[float]) -> dict[str, float | None]:
    return {
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "max": max(values) if values else None,
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def parse_gpu_log(path: Path) -> list[GpuSample]:
    samples: list[GpuSample] = []
    current_ts: float | None = None
    current_utils: dict[int, int] = {}
    for raw_line in path.read_text(errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "---":
            if current_ts is not None and current_utils:
                samples.append(GpuSample(ts=current_ts, util_by_gpu=dict(current_utils)))
            current_ts = None
            current_utils.clear()
            continue
        if current_ts is None:
            parts = line.split(maxsplit=1)
            try:
                current_ts = int(parts[0]) / 1000.0
            except (IndexError, ValueError):
                current_ts = None
            continue
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 2:
            continue
        try:
            gpu_id = int(fields[0])
            util = int(float(fields[1]))
        except ValueError:
            continue
        current_utils[gpu_id] = util
    if current_ts is not None and current_utils:
        samples.append(GpuSample(ts=current_ts, util_by_gpu=dict(current_utils)))
    return samples


def find_idle_windows(samples: list[GpuSample], gpu_ids: set[int], min_seconds: float) -> list[IdleWindow]:
    windows: list[IdleWindow] = []
    start: float | None = None
    previous_ts: float | None = None
    for sample in samples:
        all_zero = all(sample.util_by_gpu.get(gpu_id, 0) == 0 for gpu_id in gpu_ids)
        if all_zero and start is None:
            start = sample.ts
        if not all_zero and start is not None:
            end = previous_ts if previous_ts is not None else sample.ts
            window = IdleWindow(start=start, end=end)
            if window.duration >= min_seconds:
                windows.append(window)
            start = None
        previous_ts = sample.ts
    if start is not None and previous_ts is not None:
        window = IdleWindow(start=start, end=previous_ts)
        if window.duration >= min_seconds:
            windows.append(window)
    return windows


def parse_log(path: Path) -> tuple[list[TraceEvent], list[LogEvent], tuple[float | None, float | None]]:
    traces: list[TraceEvent] = []
    events: list[LogEvent] = []
    timestamp_bounds: list[float] = []
    for raw_line in path.read_text(errors="replace").splitlines():
        line = ANSI_RE.sub("", raw_line)
        if "[ROLLOUT_TRACE]" in line:
            _, _, suffix = line.partition("[ROLLOUT_TRACE]")
            try:
                payload = json.loads(suffix.strip())
            except json.JSONDecodeError:
                continue
            ts = payload.get("ts")
            stage = payload.get("stage")
            if isinstance(ts, (int, float)) and isinstance(stage, str):
                timestamp_bounds.append(float(ts))
                traces.append(TraceEvent(ts=float(ts), stage=stage, payload=payload))
            continue

        ts = _parse_log_timestamp(line)
        if ts is None:
            continue
        timestamp_bounds.append(ts)
        if "[WebOsGymTool][ServerPayload]" in line:
            events.append(LogEvent(ts=ts, kind="server_payload"))
        if "[WebOsGymTool][UnitTrace]" in line:
            events.append(LogEvent(ts=ts, kind="unit_trace"))
        if "Loop collection completed" in line:
            events.append(LogEvent(ts=ts, kind="loop_collection_completed"))
        if "Processing batch with size" in line or ("Step " in line and "metrics" in line):
            events.append(LogEvent(ts=ts, kind="trainer_or_step"))
    if not timestamp_bounds:
        return traces, events, (None, None)
    return traces, events, (min(timestamp_bounds), max(timestamp_bounds))


def _parse_log_timestamp(line: str) -> float | None:
    match = LOG_TS_RE.search(line)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
    except ValueError:
        return None


def _build_intervals(traces: Iterable[TraceEvent]) -> dict[str, list[tuple[float, float, dict[str, Any]]]]:
    by_key: dict[tuple[str, str], TraceEvent] = {}
    intervals: dict[str, list[tuple[float, float, dict[str, Any]]]] = defaultdict(list)
    for event in sorted(traces, key=lambda item: item.ts):
        stage = event.stage
        payload = event.payload
        if stage == "llm_manager.remote_generate_begin":
            key = str(payload.get("request_instance_id") or payload.get("request_id") or event.ts)
            by_key[("remote_generate", key)] = event
        elif stage in {"llm_manager.remote_generate_done", "llm_manager.remote_generate_error"}:
            key = str(payload.get("request_instance_id") or payload.get("request_id") or event.ts)
            begin = by_key.pop(("remote_generate", key), None)
            if begin is not None:
                intervals["remote_generate"].append((begin.ts, event.ts, event.payload))
        elif stage == "web_tool.action_http_begin":
            key = str(payload.get("tool_request_id") or payload.get("agent_request_id") or event.ts)
            by_key[("action_http", key)] = event
        elif stage in {"web_tool.action_http_done", "web_tool.action_http_error"}:
            key = str(payload.get("tool_request_id") or payload.get("agent_request_id") or event.ts)
            begin = by_key.pop(("action_http", key), None)
            if begin is not None:
                intervals["action_http"].append((begin.ts, event.ts, event.payload))

    for event in traces:
        if event.stage != "web_agent.generation_input_build_done":
            continue
        elapsed_ms = event.payload.get("elapsed_ms")
        if isinstance(elapsed_ms, (int, float)):
            intervals["prompt_build"].append((event.ts - float(elapsed_ms) / 1000.0, event.ts, event.payload))
    return intervals


def _overlaps(start: float, end: float, window: IdleWindow) -> bool:
    return start <= window.end and end >= window.start


def analyze(
    *,
    log_path: Path,
    gpu_log_path: Path,
    gpu_ids: set[int],
    min_idle_seconds: float = 20.0,
    trim_to_log_time: bool = True,
) -> dict[str, Any]:
    samples = parse_gpu_log(gpu_log_path)
    traces, log_events, log_bounds = parse_log(log_path)
    if trim_to_log_time and log_bounds[0] is not None and log_bounds[1] is not None:
        start, end = log_bounds
        samples = [sample for sample in samples if start <= sample.ts <= end]

    windows = find_idle_windows(samples, gpu_ids, min_idle_seconds)
    intervals = _build_intervals(traces)
    durations = [window.duration for window in windows]

    legacy_by_window = []
    for window in windows:
        counts = Counter(event.kind for event in log_events if window.start <= event.ts <= window.end)
        legacy_by_window.append(counts)
    total_legacy = Counter()
    for counts in legacy_by_window:
        total_legacy.update(counts)

    phase_intervals: dict[str, Any] = {}
    phase_overlap: dict[str, Any] = {}
    for name in ("prompt_build", "action_http", "remote_generate"):
        phase_values = [(end - start) * 1000.0 for start, end, _ in intervals.get(name, [])]
        phase_intervals[name] = {"count": len(phase_values), "duration_ms": _stats(phase_values)}
        active_counts = [
            sum(1 for start, end, _ in intervals.get(name, []) if _overlaps(start, end, window)) for window in windows
        ]
        phase_overlap[name] = {
            "windows_with_overlap": sum(1 for count in active_counts if count),
            "max_active_in_window": max(active_counts) if active_counts else 0,
        }

    sglang_done = [event.payload for event in traces if event.stage == "sglang.generate_request_done"]
    sglang_meta = {}
    for field in ("elapsed_ms", "queue_time", "prefill_launch_delay", "prefill_launch_latency", "inference_time"):
        values = [float(payload[field]) for payload in sglang_done if isinstance(payload.get(field), (int, float))]
        sglang_meta[field] = {"count": len(values), **_stats(values)}

    return {
        "inputs": {
            "log": str(log_path),
            "gpu_log": str(gpu_log_path),
            "rollout_gpus": sorted(gpu_ids),
            "gpu_samples": len(samples),
            "rollout_trace_events": len(traces),
            "legacy_events": len(log_events),
            "log_time_bounds": log_bounds,
            "trim_to_log_time": trim_to_log_time,
        },
        "all_zero_windows": {
            "count": len(windows),
            "duration_s": _stats(durations),
        },
        "trace_event_counts": dict(Counter(event.stage for event in traces)),
        "legacy_events_inside_windows": dict(total_legacy),
        "windows_with_no_legacy_events": sum(1 for counts in legacy_by_window if not counts),
        "phase_intervals": phase_intervals,
        "phase_overlap": phase_overlap,
        "sglang_done_meta": sglang_meta,
    }


def print_summary(summary: dict[str, Any], *, min_idle_seconds: float) -> None:
    inputs = summary["inputs"]
    print("=== inputs ===")
    print(f"log={inputs['log']}")
    print(f"gpu_log={inputs['gpu_log']}")
    print(f"rollout_gpus={inputs['rollout_gpus']}")
    print(f"gpu_samples={inputs['gpu_samples']}")
    print(f"rollout_trace_events={inputs['rollout_trace_events']}")
    print(f"legacy_events={inputs['legacy_events']}")
    log_start, log_end = inputs["log_time_bounds"]
    print(f"log_time_bounds={_fmt(log_start)}..{_fmt(log_end)}")
    print(f"trim_to_log_time={inputs['trim_to_log_time']}")

    idle = summary["all_zero_windows"]
    print("\n=== all-zero rollout GPU windows ===")
    print(f"count>={min_idle_seconds:.1f}s={idle['count']}")
    durations = idle["duration_s"]
    print(
        "duration_s "
        f"p50={_fmt(durations['p50'])} "
        f"p90={_fmt(durations['p90'])} "
        f"max={_fmt(durations['max'])}"
    )

    print("\n=== trace event counts ===")
    if summary["trace_event_counts"]:
        for stage, count in Counter(summary["trace_event_counts"]).most_common():
            print(f"{stage}: {count}")
    else:
        print("no VERL_ROLLOUT_TRACE records found")

    print("\n=== legacy events inside long all-zero windows ===")
    for kind, count in Counter(summary["legacy_events_inside_windows"]).most_common():
        print(f"{kind}: {count}")
    print(f"windows_with_no_legacy_events={summary['windows_with_no_legacy_events']}")

    print("\n=== phase intervals ===")
    for name in ("prompt_build", "action_http", "remote_generate"):
        item = summary["phase_intervals"][name]
        stats = item["duration_ms"]
        print(
            f"{name}: count={item['count']} "
            f"p50_ms={_fmt(stats['p50'])} "
            f"p90_ms={_fmt(stats['p90'])} "
            f"max_ms={_fmt(stats['max'])}"
        )

    if summary["inputs"]["rollout_trace_events"]:
        print("\n=== all-zero window overlap with traced phases ===")
        for name in ("prompt_build", "action_http", "remote_generate"):
            item = summary["phase_overlap"][name]
            print(
                f"{name}: windows_with_overlap={item['windows_with_overlap']} "
                f"max_active_in_window={item['max_active_in_window']}"
            )

        print("\n=== sglang done meta ===")
        for field, item in summary["sglang_done_meta"].items():
            print(
                f"{field}: count={item['count']} "
                f"p50={_fmt(item['p50'])} "
                f"p90={_fmt(item['p90'])} "
                f"max={_fmt(item['max'])}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--gpu-log", required=True)
    parser.add_argument("--gpus", default="4,5,6,7")
    parser.add_argument("--min-idle-seconds", type=float, default=20.0)
    parser.add_argument("--no-trim-to-log-time", action="store_false", dest="trim_to_log_time")
    parser.set_defaults(trim_to_log_time=True)
    args = parser.parse_args()
    gpu_ids = {int(part) for part in args.gpus.split(",") if part.strip()}
    summary = analyze(
        log_path=Path(args.log),
        gpu_log_path=Path(args.gpu_log),
        gpu_ids=gpu_ids,
        min_idle_seconds=args.min_idle_seconds,
        trim_to_log_time=args.trim_to_log_time,
    )
    print_summary(summary, min_idle_seconds=args.min_idle_seconds)


if __name__ == "__main__":
    main()

