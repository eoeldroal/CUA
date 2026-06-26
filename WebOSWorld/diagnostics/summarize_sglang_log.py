#!/usr/bin/env python3
"""Summarize SGLang server logs for rollout-utilization diagnosis."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

PREFILL_RE = re.compile(
    r"Prefill batch, .*?#new-token: (?P<new_token>\d+), .*?"
    r"#running-req: (?P<running_req>\d+), #queue-req: (?P<queue_req>\d+), "
    r"#pending-token: (?P<pending_token>\d+), .*?"
    r"input throughput \(token/s\): (?P<input_throughput>[0-9.]+)"
)

DECODE_RE = re.compile(
    r"Decode batch, #running-req: (?P<running_req>\d+), "
    r"#full token: (?P<full_token>\d+), .*?"
    r"gen throughput \(token/s\): (?P<gen_throughput>[0-9.]+), "
    r"#queue-req: (?P<queue_req>\d+)"
)

QWENVL_PERF_RE = re.compile(
    r"\[QwenVLProcessor Perf\] rid='(?P<rid>[^']+)', "
    r"load_time: (?P<load_ms>[0-9.]+) ms, "
    r"preprocess_time: (?P<preprocess_ms>[0-9.]+) ms, "
    r"process_time: (?P<process_ms>[0-9.]+) ms, "
    r"get_rope_index_time: (?P<rope_ms>[0-9.]+) ms, "
    r"total_time: (?P<total_ms>[0-9.]+) ms"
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
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p99": _percentile(values, 0.99),
        "max": max(values) if values else None,
    }


def _as_int(match: re.Match[str], name: str) -> int:
    return int(match.group(name))


def _as_float(match: re.Match[str], name: str) -> float:
    return float(match.group(name))


def summarize_sglang_log(path: Path) -> dict[str, Any]:
    prefill_estimated_ms: list[float] = []
    prefill_pending_tokens: list[float] = []
    prefill_new_tokens: list[float] = []
    prefill_queue_req_nonzero = 0
    prefill_count = 0

    decode_gen_throughput: list[float] = []
    decode_full_tokens: list[float] = []
    decode_queue_req_nonzero = 0
    decode_count = 0

    qwen_load_ms: list[float] = []
    qwen_process_ms: list[float] = []
    qwen_rope_ms: list[float] = []
    qwen_total_ms: list[float] = []

    for line in Path(path).read_text(errors="replace").splitlines():
        prefill_match = PREFILL_RE.search(line)
        if prefill_match:
            prefill_count += 1
            new_token = _as_int(prefill_match, "new_token")
            throughput = _as_float(prefill_match, "input_throughput")
            if throughput > 0:
                prefill_estimated_ms.append(new_token / throughput * 1000.0)
            prefill_new_tokens.append(float(new_token))
            prefill_pending_tokens.append(float(_as_int(prefill_match, "pending_token")))
            if _as_int(prefill_match, "queue_req") > 0:
                prefill_queue_req_nonzero += 1
            continue

        decode_match = DECODE_RE.search(line)
        if decode_match:
            decode_count += 1
            decode_gen_throughput.append(_as_float(decode_match, "gen_throughput"))
            decode_full_tokens.append(float(_as_int(decode_match, "full_token")))
            if _as_int(decode_match, "queue_req") > 0:
                decode_queue_req_nonzero += 1
            continue

        perf_match = QWENVL_PERF_RE.search(line)
        if perf_match:
            qwen_load_ms.append(_as_float(perf_match, "load_ms"))
            qwen_process_ms.append(_as_float(perf_match, "process_ms"))
            qwen_rope_ms.append(_as_float(perf_match, "rope_ms"))
            qwen_total_ms.append(_as_float(perf_match, "total_ms"))

    return {
        "path": str(path),
        "prefill": {
            "count": prefill_count,
            "queue_req_nonzero": prefill_queue_req_nonzero,
            "new_tokens": _stats(prefill_new_tokens),
            "pending_tokens": _stats(prefill_pending_tokens),
            "estimated_ms": _stats(prefill_estimated_ms),
        },
        "decode": {
            "count": decode_count,
            "queue_req_nonzero": decode_queue_req_nonzero,
            "full_tokens": _stats(decode_full_tokens),
            "gen_throughput": _stats(decode_gen_throughput),
        },
        "qwen_vl_processor": {
            "count": len(qwen_total_ms),
            "load_ms": _stats(qwen_load_ms),
            "process_ms": _stats(qwen_process_ms),
            "rope_ms": _stats(qwen_rope_ms),
            "total_ms": _stats(qwen_total_ms),
        },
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


def print_summary(summary: dict[str, Any]) -> None:
    print("=== sglang log summary ===")
    print(f"path={summary['path']}")
    prefill = summary["prefill"]
    print(f"prefill_count={prefill['count']} queue_req_nonzero={prefill['queue_req_nonzero']}")
    _print_stats("prefill.new_tokens", prefill["new_tokens"])
    _print_stats("prefill.pending_tokens", prefill["pending_tokens"])
    _print_stats("prefill.estimated_ms", prefill["estimated_ms"])
    decode = summary["decode"]
    print(f"decode_count={decode['count']} queue_req_nonzero={decode['queue_req_nonzero']}")
    _print_stats("decode.full_tokens", decode["full_tokens"])
    _print_stats("decode.gen_throughput", decode["gen_throughput"])
    qwen = summary["qwen_vl_processor"]
    print(f"qwen_vl_processor_count={qwen['count']}")
    _print_stats("qwen_vl.load_ms", qwen["load_ms"])
    _print_stats("qwen_vl.process_ms", qwen["process_ms"])
    _print_stats("qwen_vl.rope_ms", qwen["rope_ms"])
    _print_stats("qwen_vl.total_ms", qwen["total_ms"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()
    summary = summarize_sglang_log(args.path)
    if args.json:
        print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    else:
        print_summary(summary)


if __name__ == "__main__":
    main()
