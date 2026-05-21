from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    data_file: str
    score_mode: str


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    benchmark: str
    messages: list[dict[str, Any]]
    image_bytes: bytes
    ground_truth: str
    extra_info: dict[str, Any]


def get_benchmark_spec(benchmark_name: str, data_root: str) -> BenchmarkSpec:
    normalized = benchmark_name.strip().lower()
    root = Path(data_root)
    mapping = {
        "vstar": BenchmarkSpec(
            name="vstar",
            data_file=str(root / "vstar-bench" / "data" / "test-00000-of-00001.parquet"),
            score_mode="mcq",
        ),
        "hrbench_4k": BenchmarkSpec(
            name="hrbench_4k",
            data_file=str(root / "HR-Bench" / "hr_bench_4k.parquet"),
            score_mode="mcq",
        ),
        "hrbench_8k": BenchmarkSpec(
            name="hrbench_8k",
            data_file=str(root / "HR-Bench" / "hr_bench_8k.parquet"),
            score_mode="mcq",
        ),
        "chartqapro": BenchmarkSpec(
            name="chartqapro",
            data_file=str(root / "ChartQAPro" / "data" / "test-00000-of-00001.parquet"),
            score_mode="chartqapro",
        ),
    }
    try:
        return mapping[normalized]
    except KeyError as exc:
        supported = ", ".join(sorted(mapping))
        raise ValueError(f"Unsupported benchmark_name={benchmark_name!r}. Supported: {supported}") from exc


def iter_samples(
    *,
    benchmark_names: Iterable[str],
    data_root: str,
    max_samples_per_benchmark: int | None = None,
) -> list[BenchmarkSample]:
    samples: list[BenchmarkSample] = []
    for benchmark_name in benchmark_names:
        spec = get_benchmark_spec(benchmark_name, data_root)
        rows = _load_rows(spec.data_file, limit=max_samples_per_benchmark)
        for row_idx, row in enumerate(rows):
            samples.append(_adapt_row(spec.name, row, row_idx=row_idx))
    return samples


def _load_rows(path: str, *, limit: int | None = None) -> list[dict[str, Any]]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        if limit is not None:
            table = table.slice(0, limit)
        return table.to_pylist()
    elif path.endswith(".json") or path.endswith(".jsonl"):
        rows: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            if path.endswith(".jsonl"):
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
                        if limit is not None and len(rows) >= limit:
                            break
            else:
                loaded = json.load(f)
                if not isinstance(loaded, list):
                    raise TypeError(f"Expected JSON list in {path}, got {type(loaded).__name__}")
                rows = loaded[:limit] if limit is not None else loaded
        return rows
    else:
        raise ValueError(f"Unsupported file format: {path}")


def _base_system_prompt() -> str:
    return "You are a helpful assistant."


def _user_with_image(text: str, image_bytes: bytes) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": _image_bytes_to_data_uri(image_bytes)}},
            {"type": "text", "text": text.strip()},
        ],
    }


def _image_entry_to_bytes(image_entry: Any) -> bytes:
    if isinstance(image_entry, dict) and "bytes" in image_entry:
        return bytes(image_entry["bytes"])
    if isinstance(image_entry, bytes):
        return image_entry
    if isinstance(image_entry, bytearray):
        return bytes(image_entry)
    try:
        from PIL import Image

        if isinstance(image_entry, Image.Image):
            buf = BytesIO()
            image_entry.convert("RGB").save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        pass
    raise TypeError(f"Unsupported image entry type: {type(image_entry).__name__}")


def _adapt_row(benchmark_name: str, row: dict[str, Any], *, row_idx: int) -> BenchmarkSample:
    if benchmark_name == "vstar":
        question = row["text"]
        choices = _extract_mcq_choices(question)
        image_bytes = _image_entry_to_bytes(row["image"])
        messages = [
            {"role": "system", "content": _base_system_prompt()},
            _user_with_image(question, image_bytes),
        ]
        extra_info = {
            "index": str(row["question_id"]),
            "question": question,
            "choices": choices,
            "score_mode": "mcq",
            "benchmark_name": "vstar",
        }
        return BenchmarkSample(
            sample_id=f"vstar-{row['question_id']}",
            benchmark="vstar",
            messages=messages,
            image_bytes=image_bytes,
            ground_truth=str(row["label"]),
            extra_info=extra_info,
        )

    if benchmark_name in {"hrbench_4k", "hrbench_8k"}:
        question = row["question"]
        choices = {letter: row[letter] for letter in ["A", "B", "C", "D"]}
        image_bytes = base64.b64decode(row["image"])
        prompt = "\n".join(
            [
                question.strip(),
                *(f"({letter}) {choices[letter]}" for letter in ["A", "B", "C", "D"]),
                "Answer with the option's letter from the given choices directly.",
            ]
        )
        messages = [
            {"role": "system", "content": _base_system_prompt()},
            _user_with_image(prompt, image_bytes),
        ]
        extra_info = {
            "index": str(row["index"]),
            "question": question,
            "choices": choices,
            "category": row.get("category"),
            "score_mode": "mcq",
            "benchmark_name": benchmark_name,
        }
        return BenchmarkSample(
            sample_id=f"{benchmark_name}-{row['index']}",
            benchmark=benchmark_name,
            messages=messages,
            image_bytes=image_bytes,
            ground_truth=str(row["answer"]),
            extra_info=extra_info,
        )

    if benchmark_name == "chartqapro":
        questions = list(row["Question"])
        answers = list(row["Answer"])
        image_bytes = bytes(row["image"])
        messages: list[dict[str, Any]] = [{"role": "system", "content": _base_system_prompt()}]
        for turn_idx, question in enumerate(questions):
            if turn_idx == 0:
                messages.append(_user_with_image(question, image_bytes))
            else:
                messages.append({"role": "user", "content": question.strip()})
            if turn_idx < len(questions) - 1:
                messages.append({"role": "assistant", "content": answers[turn_idx]})
        final_question = questions[-1]
        final_answer = answers[-1]
        extra_info = {
            "index": f"chartqapro-{row_idx}",
            "question": final_question,
            "question_type": row.get("Question Type"),
            "paragraph": row.get("Paragraph", ""),
            "year_flags": list(row.get("Year") or []),
            "score_mode": "chartqapro",
            "benchmark_name": "chartqapro",
        }
        return BenchmarkSample(
            sample_id=str(extra_info["index"]),
            benchmark="chartqapro",
            messages=messages,
            image_bytes=image_bytes,
            ground_truth=str(final_answer),
            extra_info=extra_info,
        )

    raise ValueError(f"Unsupported benchmark_name={benchmark_name!r}")


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info=None,
    *,
    require_answer_tags: bool = False,
) -> dict[str, Any]:
    extra_info = extra_info or {}
    answer_text = ""
    is_format_error = False
    try:
        answer_text, is_format_error = _extract_answer_text(
            str(solution_str or ""),
            require_answer_tags=require_answer_tags,
        )
        score_mode = str(extra_info.get("score_mode", "mcq")).lower()
        if score_mode == "chartqapro":
            result = _score_chartqapro(answer_text, str(ground_truth), extra_info)
        else:
            result = _score_mcq(answer_text, str(ground_truth), extra_info)
    except Exception as exc:
        result = {
            "score": 0.0,
            "acc": 0.0,
            "score_error": type(exc).__name__,
            "score_error_message": str(exc),
        }
        is_format_error = True

    result["format_error"] = float(is_format_error)
    result["answer_text"] = answer_text
    result["benchmark"] = data_source
    return result


def _extract_answer_text(solution_str: str, *, require_answer_tags: bool = False) -> tuple[str, bool]:
    is_format_error = False
    if solution_str.count("<think>") != solution_str.count("</think>"):
        is_format_error = True

    predict_no_think = (
        solution_str.split("</think>")[-1].strip() if "</think>" in solution_str else solution_str.strip()
    )
    if require_answer_tags and predict_no_think.count("<answer>") != predict_no_think.count("</answer>"):
        is_format_error = True

    answer_match = re.search(r"<answer>(.*?)</answer>", predict_no_think, re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip(), is_format_error

    if require_answer_tags:
        is_format_error = True
    tool_response_match = re.search(
        r"</tool_response>\s*assistant\s*\n(.*?)$",
        predict_no_think,
        re.DOTALL | re.MULTILINE,
    )
    if tool_response_match:
        return tool_response_match.group(1).strip(), is_format_error

    remaining_content = predict_no_think
    remaining_content = re.sub(r"<tool_call>.*?</tool_call>", "", remaining_content, flags=re.DOTALL)
    remaining_content = re.sub(r"<tool_response>.*?</tool_response>", "", remaining_content, flags=re.DOTALL)
    remaining_content = re.sub(r"\b(user|assistant)\b", "", remaining_content)
    return (remaining_content.strip() or solution_str.strip()), is_format_error


def _score_mcq(answer_text: str, ground_truth: str, extra_info: dict[str, Any]) -> dict[str, Any]:
    raw_choices = extra_info.get("choices") or {}
    choices = {
        str(letter).strip().upper(): choice_text
        for letter, choice_text in raw_choices.items()
        if isinstance(choice_text, str) and choice_text.strip()
    }
    predicted = _parse_mcq_prediction(answer_text, choices)
    acc = 1.0 if predicted == str(ground_truth).strip().upper() else 0.0
    return {
        "score": acc,
        "acc": acc,
        "predicted_answer": predicted,
        "ground_truth_answer": str(ground_truth).strip().upper(),
    }


def _score_chartqapro(answer_text: str, ground_truth: str, extra_info: dict[str, Any]) -> dict[str, Any]:
    question_type = extra_info.get("question_type", "")
    year_flags = list(extra_info.get("year_flags") or [])
    if question_type == "Conversational":
        year_flags = year_flags[-1:]
    always_use_exact_match = question_type in {"Fact Checking", "Multi Choice"}
    acc = _relaxed_correctness_chartqapro(
        ground_truth,
        answer_text.strip(".").strip("\n"),
        year_flags=year_flags,
        always_use_exact_match=always_use_exact_match,
    )
    return {
        "score": acc,
        "acc": acc,
        "question_type": question_type,
        "predicted_answer": answer_text,
        "ground_truth_answer": str(ground_truth),
    }


def _parse_mcq_prediction(answer_text: str, choices: dict[str, str]) -> str | None:
    predicted = _extract_answer_letter(answer_text)
    if predicted is not None:
        return predicted
    normalized_answer = _normalize_text(answer_text)
    matched_letters: list[str] = []
    for letter, choice_text in choices.items():
        if isinstance(choice_text, str) and choice_text.strip():
            normalized_choice = _normalize_text(choice_text)
            if normalized_answer == normalized_choice:
                return letter
            if normalized_choice and normalized_choice in normalized_answer:
                matched_letters.append(letter)
    if len(matched_letters) == 1:
        return matched_letters[0]
    return None


def _extract_answer_letter(answer_text: str) -> str | None:
    response = answer_text.strip().upper()
    patterns = [
        r"^([A-D])\s*[\.)\]]*",
        r"(?:THE\s+)?(?:ANSWER|CHOICE|OPTION)(?:\s+IS)?[\s:]+([A-D])",
        r"\(([A-D])\)",
        r"([A-D])\s*(?:\.|\)|])",
        r"(?:^|\s)([A-D])(?:\s|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def _extract_mcq_choices(question: str) -> dict[str, str]:
    matches = re.findall(r"\(([A-D])\)\s*([^\n]+)", question)
    return {letter: text.strip() for letter, text in matches}


def _fix_list_format(item: str) -> Any:
    if not isinstance(item, str):
        return item
    match = re.match(r"^\[(.*)\]$", item.strip())
    if not match:
        return item
    content = match.group(1)
    corrected = re.sub(r"(?<!['\w])(\w[^,]*?)(?!['\w])", r"'\1'", content)
    try:
        import ast

        return ast.literal_eval(f"[{corrected}]")
    except Exception:
        return item


def _parse_to_list(text: str) -> list[str] | None:
    if not isinstance(text, str):
        return None
    try:
        import ast

        parsed = ast.literal_eval(text)
    except Exception:
        return None
    if isinstance(parsed, list):
        return [str(x).strip(" '") for x in parsed]
    return None


def _relaxed_correctness_chartqapro(
    target: str,
    prediction: str,
    year_flags: list[str] | None,
    *,
    max_relative_change: float = 0.05,
    always_use_exact_match: bool = False,
) -> float:
    fixed_target = _fix_list_format(target)
    target_list = _parse_to_list(str(fixed_target)) or [str(target)]
    prediction_list = _parse_to_list(str(prediction)) or [str(prediction)]
    if year_flags is not None and len(year_flags) < len(target_list):
        year_flags = year_flags * len(target_list)

    scores: list[float] = []
    for idx in range(max(len(target_list), len(prediction_list))):
        if idx >= len(target_list) or idx >= len(prediction_list):
            scores.append(0.0)
            continue
        t_item = target_list[idx]
        p_item = prediction_list[idx]
        flag = year_flags[idx] if year_flags is not None else "NO"
        flag_cond = str(flag).upper() == "YES"
        if flag_cond or always_use_exact_match:
            scores.append(1.0 if t_item.strip().lower() == p_item.strip().lower() else 0.0)
        else:
            scores.append(_evaluate_single_chartqapro_answer(t_item, p_item, max_relative_change))
    return sum(scores) / len(scores) if scores else 0.0


def _evaluate_single_chartqapro_answer(target: str, prediction: str, max_relative_change: float = 0.05) -> float:
    t = target.strip().strip("%").strip()
    p = prediction.strip().strip("%").strip()
    t_f = _parse_float(t)
    p_f = _parse_float(p)
    if t_f is not None and p_f is not None:
        if t_f == 0.0:
            return 1.0 if p_f == 0.0 else 0.0
        change = abs(p_f - t_f) / abs(t_f)
        return 1.0 if change <= max_relative_change else 0.0
    return _anls_score(prediction=p, gold_label=t, threshold=0.5)


def _anls_score(prediction: str, gold_label: str, threshold: float = 0.5) -> float:
    pred = prediction.lower().strip()
    gold = gold_label.lower().strip()
    distance = _levenshtein_distance(pred, gold)
    norm = distance / max(len(pred), len(gold), 1)
    score = 1.0 - norm
    return score if score >= threshold else 0.0


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _parse_float(text: str) -> float | None:
    candidate = text.strip().strip("%").strip()
    try:
        return float(candidate)
    except ValueError:
        return None


def _normalize_text(text: str) -> str:
    normalized = text.strip().lower()
    normalized = normalized.replace("\u2013", "-").replace("\u2014", "-")
    normalized = normalized.replace(",", "")
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.rstrip(".")
    return normalized


def _image_bytes_to_data_uri(image_bytes: bytes) -> str:
    image = BytesIO(image_bytes)
    prefix = "data:image/png;base64,"
    encoded = base64.b64encode(image.getvalue()).decode("ascii")
    return prefix + encoded
