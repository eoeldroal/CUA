from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import BaseLoader, Environment
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from WebOSWorld.Deprecated.visual_tool_benchmark_eval import benchmark_data
from WebOSWorld.Deprecated.visual_tool_benchmark_eval.benchmark_data import BenchmarkSample, iter_samples
from WebOSWorld.Deprecated.visual_tool_benchmark_eval.standalone_eval import (
    TrainingPromptRenderer,
    ToolRuntime,
    _write_rollout_dump,
    run_sample,
    run_sample_native,
    summarize,
)


TOOL_CONFIG = ROOT / "recipe" / "deepeyes" / "configs" / "image_zoom_in_tool_config.yaml"


def _png_bytes(width: int = 96, height: int = 96) -> bytes:
    import io

    image = Image.new("RGB", (width, height), color="white")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_iter_samples_handles_actual_vstar_pil_images_and_unique_chart_ids(monkeypatch):
    def fake_load_rows(path: str, limit=None):
        if "vstar-bench" in path:
            return [
                {
                    "image": Image.new("RGB", (32, 32), color="white"),
                    "text": "What is shown?\n(A) cat\n(B) dog\n(C) bird\n(D) fish",
                    "question_id": "0",
                    "label": "A",
                }
            ]
        if "ChartQAPro" in path:
            return [
                {
                    "Question": ["same question?"],
                    "Answer": ["1"],
                    "Question Type": "Factoid",
                    "image": _png_bytes(),
                    "Year": ["NO"],
                    "Paragraph": "",
                },
                {
                    "Question": ["same question?"],
                    "Answer": ["2"],
                    "Question Type": "Factoid",
                    "image": _png_bytes(),
                    "Year": ["NO"],
                    "Paragraph": "",
                },
            ]
        raise AssertionError(path)

    monkeypatch.setattr(benchmark_data, "_load_rows", fake_load_rows)

    samples = iter_samples(
        benchmark_names=["vstar", "chartqapro"],
        data_root="/unused",
    )

    assert samples[0].sample_id == "vstar-0"
    assert samples[0].image_bytes.startswith(b"\x89PNG")
    chart_ids = [sample.sample_id for sample in samples if sample.benchmark == "chartqapro"]
    assert chart_ids == ["chartqapro-0", "chartqapro-1"]


def _vstar_sample(answer: str = "A") -> BenchmarkSample:
    return BenchmarkSample(
        sample_id="vstar-0",
        benchmark="vstar",
        messages=[
            {"role": "system", "content": "You are a helpful assistant. You can call functions."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "text", "text": "What is shown?\n(A) cat\n(B) dog\n(C) bird\n(D) fish"},
                ],
            },
        ],
        image_bytes=_png_bytes(),
        ground_truth=answer,
        extra_info={
            "question": "What is shown?",
            "choices": {"A": "cat", "B": "dog", "C": "bird", "D": "fish"},
            "score_mode": "mcq",
        },
    )


class _FakeAsyncChatCompletions:
    def __init__(self, responses: list[SimpleNamespace]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not self._responses:
            raise AssertionError("No fake responses left.")
        response = self._responses.pop(0)
        if hasattr(response, "choices"):
            return response
        return SimpleNamespace(choices=[SimpleNamespace(message=response)])


class _FakeAsyncClient:
    def __init__(self, responses: list[SimpleNamespace]):
        self.chat = SimpleNamespace(completions=_FakeAsyncChatCompletions(responses))


def _tool_call(name: str, arguments: dict, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def _raw_tool_call(name: str, arguments: str, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


class _FakeTokenCounter:
    def __init__(self, *, tool_message_token_count: int = 8, text_token_count: int = 4):
        self.tool_message_token_count = tool_message_token_count
        self.text_token_count = text_token_count

    async def tokenize_count(self, text: str) -> int:
        return self.text_token_count

    async def count_tool_message_tokens(self, tool_message: dict[str, object]) -> int:
        return self.tool_message_token_count


class _FakeNativeClient:
    def __init__(self, responses: list[tuple[str, list[int]]]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def generate(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not self._responses:
            raise AssertionError("No fake native responses left.")
        text, output_ids = self._responses.pop(0)
        return SimpleNamespace(text=text, output_ids=output_ids, raw={})


def _render_training_template(messages: list[dict], tools: list[dict] | None = None) -> str:
    cfg = OmegaConf.load(ROOT / "recipe" / "deepeyes" / "configs" / "deepeyes_multiturn_grpo.yaml")
    template = Environment(loader=BaseLoader(), autoescape=False).from_string(
        cfg.actor_rollout_ref.model.custom_chat_template
    )
    return template.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=False,
        add_vision_id=False,
    )


def test_training_template_renders_eval_image_url_like_training_image_marker():
    runtime = ToolRuntime(str(TOOL_CONFIG))
    data_uri = "data:image/png;base64," + "A" * 8
    training_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Question"}]},
        {"role": "tool", "content": [{"type": "image"}, {"type": "text", "text": "Zoomed"}]},
    ]
    eval_messages = [
        {"role": "system", "content": "system prompt"},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": data_uri}}, {"type": "text", "text": "Question"}],
        },
        {
            "role": "tool",
            "content": [{"type": "image_url", "image_url": {"url": data_uri}}, {"type": "text", "text": "Zoomed"}],
        },
    ]

    rendered = _render_training_template(eval_messages, tools=[runtime.openai_schema()])
    assert rendered == _render_training_template(training_messages, tools=[runtime.openai_schema()])
    assert rendered.index("<|vision_start|><|image_pad|><|vision_end|>") < rendered.index("Zoomed")


def test_native_tool_response_fragment_matches_training_template_without_system_prefix():
    renderer = TrainingPromptRenderer(
        deepeyes_config_path=str(ROOT / "recipe" / "deepeyes" / "configs" / "deepeyes_multiturn_grpo.yaml")
    )
    tool_message = {
        "role": "tool",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            {"type": "text", "text": "Zoomed"},
        ],
    }
    fragment = renderer.render_tool_response_fragment(tool_message)

    assert fragment == (
        "<|im_start|>user\n"
        "<tool_response>\n"
        "<|vision_start|><|image_pad|><|vision_end|>Zoomed"
        "\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@pytest.mark.asyncio
async def test_tool_runtime_uses_training_config_and_executes_round_trip():
    runtime = ToolRuntime(str(TOOL_CONFIG))
    assert runtime.schema.function.name == "image_zoom_in_tool"
    assert runtime.schema.function.parameters.required == ["bbox_2d"]

    session = await runtime.create_session(
        _png_bytes(),
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
    )
    try:
        message, transcript, result = await session.execute(
            "image_zoom_in_tool",
            json.dumps({"bbox_2d": [0, 0, 48, 48], "label": "corner"}),
        )
    finally:
        await session.close()

    assert result["success"] is True
    assert message["role"] == "tool"
    assert isinstance(message["content"], list)
    assert message["content"][0]["type"] == "image_url"
    assert message["content"][-1]["type"] == "text"
    assert "<tool_response>" in transcript
    assert "corner" in transcript


@pytest.mark.asyncio
async def test_run_sample_handles_structured_tool_calls_and_requests_thinking():
    sample = _vstar_sample("A")
    client = _FakeAsyncClient(
        [
            SimpleNamespace(
                content="<think>inspect image</think>",
                tool_calls=[_tool_call("image_zoom_in_tool", {"bbox_2d": [0, 0, 48, 48]})],
            ),
            SimpleNamespace(content="<answer>A</answer>", tool_calls=None),
        ]
    )
    runtime = ToolRuntime(str(TOOL_CONFIG))

    result = await run_sample(
        client=client,
        model_name="fake-model",
        sample=sample,
        tool_runtime=runtime,
        max_turns=15,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=16384,
        response_length_budget=16384,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        generation_idx=0,
        num_generations=4,
        token_counter=_FakeTokenCounter(),
    )

    assert result["score"] == 1.0
    assert result["num_tool_calls"] == 1
    assert result["generation_idx"] == 0
    assert result["num_generations"] == 4

    first_call = client.chat.completions.calls[0]
    assert first_call["messages"] == sample.messages
    assert first_call["tools"] == [runtime.openai_schema()]
    assert first_call["temperature"] == 0.6
    assert first_call["top_p"] == 0.95
    assert first_call["max_tokens"] == 16384
    assert first_call["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True

    second_call_messages = client.chat.completions.calls[1]["messages"]
    assert client.chat.completions.calls[1]["max_tokens"] == 16384 - 4 - 8
    assert any(
        msg.get("role") == "assistant" and "<tool_call>" in str(msg.get("content", ""))
        for msg in second_call_messages
    )
    tool_messages = [msg for msg in second_call_messages if msg.get("role") == "tool"]
    assert tool_messages
    assert isinstance(tool_messages[0]["content"], list)
    assert tool_messages[0]["content"][0]["type"] == "image_url"
    assert tool_messages[0]["content"][-1]["type"] == "text"


@pytest.mark.asyncio
async def test_run_sample_handles_raw_xml_tool_calls_without_server_side_parser():
    xml_tool_call = (
        "<think>inspect</think>\n"
        "<tool_call>\n"
        '{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [0, 0, 48, 48]}}\n'
        "</tool_call>"
    )
    client = _FakeAsyncClient(
        [
            SimpleNamespace(content=xml_tool_call, tool_calls=None),
            SimpleNamespace(content="<answer>A</answer>", tool_calls=None),
        ]
    )
    runtime = ToolRuntime(str(TOOL_CONFIG))

    result = await run_sample(
        client=client,
        model_name="fake-model",
        sample=_vstar_sample("A"),
        tool_runtime=runtime,
        max_turns=15,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=16384,
        response_length_budget=16384,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        generation_idx=1,
        num_generations=4,
        token_counter=_FakeTokenCounter(),
    )

    assert result["score"] == 1.0
    assert result["num_tool_calls"] == 1
    assert result["tool_events"][0]["tool_name"] == "image_zoom_in_tool"
    assert result["trajectory_response_tokens"] > 0


@pytest.mark.asyncio
async def test_native_run_sample_accumulates_prompt_like_training_loop():
    tool_call_text = (
        "<think>inspect</think>\n"
        "<tool_call>\n"
        '{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [0, 0, 48, 48]}}\n'
        "</tool_call>"
    )
    client = _FakeNativeClient(
        [
            (tool_call_text, [11, 12, 13]),
            ("<answer>A</answer>", [21, 22]),
        ]
    )
    runtime = ToolRuntime(str(TOOL_CONFIG))
    renderer = TrainingPromptRenderer(
        deepeyes_config_path=str(ROOT / "recipe" / "deepeyes" / "configs" / "deepeyes_multiturn_grpo.yaml")
    )

    result = await run_sample_native(
        client=client,
        model_name="fake-model",
        sample=_vstar_sample("A"),
        tool_runtime=runtime,
        prompt_renderer=renderer,
        max_turns=15,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=16384,
        response_length_budget=16384,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        generation_idx=0,
        num_generations=4,
        token_counter=_FakeTokenCounter(text_token_count=8),
    )

    assert result["score"] == 1.0
    assert result["num_tool_calls"] == 1
    assert result["trajectory_response_tokens"] == 3 + 8 + 2
    assert len(client.calls) == 2
    assert client.calls[0]["sampling_params"]["max_new_tokens"] == 16384
    assert client.calls[0]["sampling_params"]["temperature"] == 0.6
    assert client.calls[0]["sampling_params"]["top_p"] == 0.95
    assert client.calls[0]["sampling_params"]["top_k"] == -1
    assert client.calls[0]["sampling_params"]["skip_special_tokens"] is False
    assert client.calls[0]["sampling_params"]["spaces_between_special_tokens"] is False
    assert "<|im_start|>assistant\n" in client.calls[0]["prompt_text"]
    assert client.calls[1]["prompt_text"].startswith(client.calls[0]["prompt_text"] + tool_call_text)
    assert "<tool_response>\n<|vision_start|><|image_pad|><|vision_end|>" in client.calls[1]["prompt_text"]
    assert client.calls[1]["prompt_text"].endswith("<|im_start|>assistant\n")
    assert len(client.calls[1]["image_data"]) == 2


@pytest.mark.asyncio
async def test_native_run_sample_shrinks_max_new_tokens_to_global_response_budget():
    tool_call_text = (
        "<think>inspect</think>\n"
        "<tool_call>\n"
        '{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [0, 0, 48, 48]}}\n'
        "</tool_call>"
    )
    client = _FakeNativeClient(
        [
            (tool_call_text, [11, 12, 13, 14, 15, 16]),
            ("<answer>A</answer>", [21]),
        ]
    )
    runtime = ToolRuntime(str(TOOL_CONFIG))
    renderer = TrainingPromptRenderer(
        deepeyes_config_path=str(ROOT / "recipe" / "deepeyes" / "configs" / "deepeyes_multiturn_grpo.yaml")
    )

    result = await run_sample_native(
        client=client,
        model_name="fake-model",
        sample=_vstar_sample("A"),
        tool_runtime=runtime,
        prompt_renderer=renderer,
        max_turns=15,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=4096,
        response_length_budget=10,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        generation_idx=0,
        num_generations=4,
        token_counter=_FakeTokenCounter(text_token_count=3),
    )

    assert result["trajectory_response_tokens"] == 6 + 3 + 1
    assert client.calls[0]["sampling_params"]["max_new_tokens"] == 10
    assert client.calls[1]["sampling_params"]["max_new_tokens"] == 1


@pytest.mark.asyncio
async def test_run_sample_turns_unknown_tool_into_training_style_tool_response():
    client = _FakeAsyncClient(
        [
            SimpleNamespace(
                content="<think>try unavailable tool</think>",
                tool_calls=[_tool_call("not_a_tool", {"bbox_2d": [0, 0, 48, 48]})],
            ),
            SimpleNamespace(content="<answer>A</answer>", tool_calls=None),
        ]
    )
    runtime = ToolRuntime(str(TOOL_CONFIG))

    result = await run_sample(
        client=client,
        model_name="fake-model",
        sample=_vstar_sample("A"),
        tool_runtime=runtime,
        max_turns=15,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=16384,
        response_length_budget=16384,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        generation_idx=0,
        num_generations=4,
        token_counter=_FakeTokenCounter(),
    )

    assert result["score"] == 1.0
    assert result["num_tool_calls"] == 1
    assert result["tool_events"][0]["tool_result"]["tool_error"] == "unknown_tool"
    second_call_messages = client.chat.completions.calls[1]["messages"]
    tool_messages = [msg for msg in second_call_messages if msg.get("role") == "tool"]
    assert tool_messages
    assert isinstance(tool_messages[0]["content"], str)
    assert "Unknown function 'not_a_tool'" in tool_messages[0]["content"]


@pytest.mark.asyncio
async def test_run_sample_turns_invalid_tool_json_into_training_style_tool_response():
    client = _FakeAsyncClient(
        [
            SimpleNamespace(
                content="<think>bad json</think>",
                tool_calls=[_raw_tool_call("image_zoom_in_tool", "{bad-json")],
            ),
            SimpleNamespace(content="<answer>A</answer>", tool_calls=None),
        ]
    )
    runtime = ToolRuntime(str(TOOL_CONFIG))

    result = await run_sample(
        client=client,
        model_name="fake-model",
        sample=_vstar_sample("A"),
        tool_runtime=runtime,
        max_turns=15,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=16384,
        response_length_budget=16384,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        generation_idx=0,
        num_generations=4,
        token_counter=_FakeTokenCounter(),
    )

    assert result["score"] == 1.0
    assert result["num_tool_calls"] == 1
    assert result["tool_events"][0]["tool_result"]["tool_error"] == "invalid_json"
    second_call_messages = client.chat.completions.calls[1]["messages"]
    tool_messages = [msg for msg in second_call_messages if msg.get("role") == "tool"]
    assert tool_messages
    assert isinstance(tool_messages[0]["content"], str)
    assert "Invalid JSON in arguments for 'image_zoom_in_tool'" in tool_messages[0]["content"]


@pytest.mark.asyncio
async def test_run_sample_enforces_global_response_budget_before_tool_observation_append():
    client = _FakeAsyncClient(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="<think>inspect image</think>",
                            tool_calls=[_tool_call("image_zoom_in_tool", {"bbox_2d": [0, 0, 48, 48]})],
                        )
                    )
                ],
                usage=SimpleNamespace(completion_tokens=10),
            ),
        ]
    )
    runtime = ToolRuntime(str(TOOL_CONFIG))

    result = await run_sample(
        client=client,
        model_name="fake-model",
        sample=_vstar_sample("A"),
        tool_runtime=runtime,
        max_turns=15,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_tokens=16384,
        response_length_budget=12,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        generation_idx=0,
        num_generations=4,
        token_counter=_FakeTokenCounter(tool_message_token_count=8, text_token_count=4),
    )

    assert client.chat.completions.calls[0]["max_tokens"] == 12
    assert result["num_tool_calls"] == 1
    assert result["trajectory_response_tokens"] == 10
    assert result["tool_events"][0]["tool_response_budget_overflow"] is True
    assert not any(msg.get("role") == "tool" for msg in result["full_messages"])


def test_summarize_and_rollout_dump_follow_validation_convention(tmp_path: Path):
    results = [
        {
            "sample_id": "vstar-0",
            "benchmark": "vstar",
            "ground_truth": "A",
            "generation_idx": i,
            "num_generations": 4,
            "score": score,
            "metrics": {
                "score": score,
                "acc": score,
                "predicted_answer": pred,
                "ground_truth_answer": "A",
                "format_error": 0.0,
                "answer_text": pred,
                "benchmark": "vstar",
            },
            "num_turns": 2,
            "num_tool_calls": 1,
            "transcript": f"<answer>{pred}</answer>",
            "prompt_messages": _vstar_sample("A").messages,
            "full_messages": _vstar_sample("A").messages,
            "tool_events": [{"turn": 1, "tool_name": "image_zoom_in_tool"}],
        }
        for i, (score, pred) in enumerate([(1.0, "A"), (0.0, "B"), (1.0, "A"), (1.0, "A")])
    ]

    summary = summarize(results)
    assert summary["overall"]["num_generations"] == 4
    assert summary["per_benchmark"]["vstar"]["num_generations"] == 4
    assert summary["validation_metrics"]["per_benchmark"]["vstar"]["score"]["mean@4"] == pytest.approx(0.75)
    assert "maj@4/mean" in summary["validation_metrics"]["per_benchmark"]["vstar"]["score"]

    dump_dir = tmp_path / "benchmark_eval_dumps"
    _write_rollout_dump(str(dump_dir), results, summary)

    dump_files = list((dump_dir / "vstar").glob("*.jsonl"))
    assert dump_files, "expected per-benchmark jsonl dump"
    lines = dump_files[0].read_text(encoding="utf-8").strip().splitlines()
    first = json.loads(lines[0])
    assert first["sample_id"] == "vstar-0"
    assert first["generation_idx"] == 0
    assert "tool_events" in first
    assert "messages" in first

    summary_files = list(dump_dir.glob("*_summary.json"))
    assert summary_files, "expected summary dump"
