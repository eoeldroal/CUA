import json
import math
import os
import time
from collections.abc import Sequence
from typing import Any

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"", "0", "false", "no", "off"}
_MAX_STRING_LEN = 512
_MAX_SEQUENCE_LEN = 32


def _parse_trace_level(raw_value: str | None) -> int:
    if raw_value is None:
        return 0
    normalized = raw_value.strip().lower()
    if normalized in _TRUE_VALUES:
        return 1
    if normalized in _FALSE_VALUES:
        return 0
    try:
        return max(0, int(normalized))
    except ValueError:
        return 0


def rollout_trace_level() -> int:
    return _parse_trace_level(os.getenv("VERL_ROLLOUT_TRACE"))


def get_rollout_trace_level() -> int:
    return rollout_trace_level()


def rollout_trace_enabled(level: int = 1) -> bool:
    return rollout_trace_level() >= int(level)


def is_rollout_trace_enabled(level: int = 1) -> bool:
    return rollout_trace_enabled(level)


def should_enable_qwenvl_processor_debug() -> bool:
    return (
        rollout_trace_enabled(1)
        and os.getenv("VERL_ROLLOUT_TRACE_QWENVL_DEBUG", "").strip().lower() in _TRUE_VALUES
    )


def _sanitize_scalar(value: Any) -> Any | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        if len(value) <= _MAX_STRING_LEN:
            return value
        return f"{value[:_MAX_STRING_LEN]}...<truncated>"
    return None


def _sanitize_value(value: Any) -> Any | None:
    scalar = _sanitize_scalar(value)
    if scalar is not None or value is None:
        return scalar
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        if len(value) > _MAX_SEQUENCE_LEN:
            return None
        sanitized_items = [_sanitize_scalar(item) for item in value]
        if any(item is None for item in sanitized_items):
            return None
        return sanitized_items
    return None


def _sanitize_fields(fields: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in fields.items():
        sanitized_value = _sanitize_value(value)
        if sanitized_value is not None or value is None:
            sanitized[str(key)] = sanitized_value
    return sanitized


def trace_rollout_phase(stage: str, *, level: int = 1, **fields: Any) -> None:
    if not rollout_trace_enabled(level):
        return
    payload = {
        "event": "rollout_phase",
        "stage": str(stage),
        "ts": time.time(),
        "pid": os.getpid(),
        "mono_ns": time.monotonic_ns(),
        **_sanitize_fields(fields),
    }
    print(
        f"[ROLLOUT_TRACE] {json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True)}",
        flush=True,
    )
