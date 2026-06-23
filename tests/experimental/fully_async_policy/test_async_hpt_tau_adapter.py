import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from verl.experimental.fully_async_policy.hpt_payload import (
    HptSftPayload,
    HptTauStore,
    HptTauToAgentLoopOutputAdapter,
)
from verl.protocol import DataProto
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn


class _TinyChatTokenizer:
    pad_token_id = 0
    padding_side = "right"

    _ROLE_PREFIX = {
        "system": 10,
        "user": 20,
        "assistant": 30,
        "tool": 40,
    }
    _ROLE_SUFFIX = {
        "system": 11,
        "user": 21,
        "assistant": 31,
        "tool": 41,
    }

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=False,
        tools=None,
        return_dict=False,
        **kwargs,
    ):
        del tools, kwargs
        token_ids = []
        for message in messages:
            role = message["role"]
            token_ids.append(self._ROLE_PREFIX[role])
            token_ids.extend(self._content_token_ids(message.get("content", "")))
            token_ids.append(self._ROLE_SUFFIX[role])
        if add_generation_prompt:
            token_ids.append(self._ROLE_PREFIX["assistant"])
        if return_dict:
            return {
                "input_ids": torch.tensor([token_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
            }
        return token_ids if tokenize else self.decode(token_ids, skip_special_tokens=False)

    def pad(self, encoded, *, padding, max_length, return_tensors, return_attention_mask=True):
        assert padding == "max_length"
        assert return_tensors == "pt"
        ids = list(encoded["input_ids"])
        pad_width = max_length - len(ids)
        if pad_width < 0:
            raise ValueError("sequence is longer than max_length")
        if self.padding_side == "left":
            padded = [self.pad_token_id] * pad_width + ids
            attention = [0] * pad_width + [1] * len(ids)
        else:
            padded = ids + [self.pad_token_id] * pad_width
            attention = [1] * len(ids) + [0] * pad_width
        result = {"input_ids": torch.tensor([padded], dtype=torch.long)}
        if return_attention_mask:
            result["attention_mask"] = torch.tensor([attention], dtype=torch.long)
        return result

    def decode(self, token_ids, skip_special_tokens=True):
        chars = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id >= 1000:
                chars.append(chr(token_id - 1000))
            elif not skip_special_tokens:
                chars.append(f"<{token_id}>")
        return "".join(chars)

    def _content_token_ids(self, content):
        if isinstance(content, str):
            return [1000 + ord(ch) for ch in content]
        token_ids = []
        for item in content:
            if item.get("type") == "text":
                token_ids.extend(1000 + ord(ch) for ch in item.get("text", ""))
            elif item.get("type") == "image":
                token_ids.append(9001)
            elif item.get("type") == "video":
                token_ids.append(9002)
        return token_ids


class _QwenReasoningToolTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=False,
        tools=None,
        return_dict=False,
        **kwargs,
    ):
        del tools, kwargs
        text = "".join(self._render_message(message) for message in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        token_ids = self._encode(text)
        if return_dict:
            return {
                "input_ids": torch.tensor([token_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
            }
        return token_ids if tokenize else text

    def pad(self, encoded, *, padding, max_length, return_tensors, return_attention_mask=True):
        return _TinyChatTokenizer().pad(
            encoded,
            padding=padding,
            max_length=max_length,
            return_tensors=return_tensors,
            return_attention_mask=return_attention_mask,
        )

    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return "".join(chr(int(token_id) - 1000) for token_id in token_ids if int(token_id) >= 1000)

    @staticmethod
    def _encode(text):
        return [1000 + ord(ch) for ch in text]

    def _render_message(self, message):
        role = message["role"]
        content = self._render_content(message.get("content", ""))
        if role == "assistant":
            text = "<|im_start|>assistant\n"
            reasoning = message.get("reasoning_content")
            if reasoning is not None:
                text += f"<think>\n{reasoning}\n</think>\n\n"
            text += content
            for tool_call in message.get("tool_calls", []) or []:
                function = tool_call.get("function", {})
                name = function.get("name", "")
                arguments = json.dumps(function.get("arguments", {}), sort_keys=True)
                text += f"<tool_call>\n<function={name}>\n{arguments}\n</function>\n</tool_call>\n"
            return text + "<|im_end|>\n"
        if role == "tool":
            return f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
        return f"<|im_start|>{role}\n{content}<|im_end|>\n"

    def _render_content(self, content):
        if isinstance(content, str):
            return content
        rendered = []
        for item in content:
            if item.get("type") == "text":
                rendered.append(item.get("text", ""))
            elif item.get("type") == "image":
                rendered.append("<image>")
            elif item.get("type") == "video":
                rendered.append("<video>")
        return "".join(rendered)


class _UnsafeReasoningToolTokenizer(_QwenReasoningToolTokenizer):
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=False,
        tools=None,
        return_dict=False,
        **kwargs,
    ):
        text = "".join(self._render_message(message) for message in messages)
        if add_generation_prompt:
            text += "<|different_assistant_start|>"
        token_ids = self._encode(text)
        if return_dict:
            return {
                "input_ids": torch.tensor([token_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
            }
        return token_ids if tokenize else text


class _ExpandingImageProcessor(_QwenReasoningToolTokenizer):
    image_token_id = 9001
    video_token_id = 9002
    image_repeat = 4
    image_processor = SimpleNamespace(merge_size=1)

    def __init__(self):
        self.tokenizer = _ImageAwareRawTemplateTokenizer(self.image_token_id)

    def __call__(
        self,
        *,
        text,
        images=None,
        videos=None,
        video_metadata=None,
        return_tensors=None,
        do_sample_frames=False,
        **kwargs,
    ):
        del videos, video_metadata, return_tensors, do_sample_frames, kwargs
        raw_text = text[0]
        image_count = 0 if images is None else len(images)
        parts = raw_text.split("<image>")
        if len(parts) - 1 != image_count:
            raise ValueError(f"image placeholder count mismatch: text={len(parts) - 1} images={image_count}")
        token_ids = []
        for index, part in enumerate(parts):
            token_ids.extend(self._encode(part))
            if index < len(parts) - 1:
                token_ids.extend([self.image_token_id] * self.image_repeat)
        result = {
            "input_ids": torch.tensor([token_ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
        }
        if image_count:
            result["image_grid_thw"] = torch.tensor([[1, 1, self.image_repeat]] * image_count, dtype=torch.long)
        return result

    def decode(self, token_ids, skip_special_tokens=True):
        chunks = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id == self.image_token_id:
                if not skip_special_tokens:
                    chunks.append("<image>")
                continue
            if token_id >= 1000:
                chunks.append(chr(token_id - 1000))
        return "".join(chunks)


class _ImageAwareRawTemplateTokenizer:
    def __init__(self, image_token_id):
        self.image_token_id = image_token_id

    def __call__(self, text, *, add_special_tokens=False):
        del add_special_tokens
        token_ids = []
        parts = text.split("<image>")
        for index, part in enumerate(parts):
            token_ids.extend(_QwenReasoningToolTokenizer._encode(part))
            if index < len(parts) - 1:
                token_ids.append(self.image_token_id)
        return {"input_ids": token_ids}


class _CountingExpandingImageProcessor(_ExpandingImageProcessor):
    def __init__(self):
        super().__init__()
        self.call_count = 0

    def __call__(self, *args, **kwargs):
        self.call_count += 1
        return super().__call__(*args, **kwargs)


class _TinyAgentLoopMaterializer(AgentLoopWorker):
    def __init__(self):
        self.tokenizer = _TinyChatTokenizer()
        self.processor = None
        self.reward_loop_worker_handles = None
        self.distillation_enabled = False
        self.rollout_config = SimpleNamespace(
            prompt_length=32,
            response_length=32,
            multi_turn=SimpleNamespace(
                web_osgym_window_enable=False,
                web_osgym_window_history_n=5,
                web_osgym_window_supervision_block_size=1,
            ),
        )


def _tau_messages():
    return [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A"},
        {"role": "tool", "content": "O"},
        {"role": "assistant", "content": "B"},
    ]


def _qwen_reasoning_tool_tau_messages():
    return [
        {"role": "system", "content": "You are a WebOS spreadsheet agent."},
        {"role": "user", "content": "Make cell A1 bold."},
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": "Initial spreadsheet screen."},
                {"type": "image", "image": "before.png"},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I need to select cell A1 and apply bold formatting.",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "computer_use",
                        "arguments": {"action": "left_click", "coordinate": [59, 128]},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": "A1 is selected after the click."},
                {"type": "image", "image": "after_click.png"},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "The task is complete after pressing the bold control.",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}},
                }
            ],
        },
    ]


def test_tau_store_loads_parquet_and_rejects_duplicate_prompt_uid(tmp_path):
    parquet_path = tmp_path / "tau.parquet"
    pd.DataFrame(
        [
            {"prompt_uid": "p0", "messages": _tau_messages()},
            {"prompt_uid": "p0", "messages": _tau_messages()},
        ]
    ).to_parquet(parquet_path)

    with pytest.raises(ValueError, match="Duplicate tau\\* prompt_uid"):
        HptTauStore.from_parquet(parquet_path, messages_key="messages")


def test_tau_store_loads_unified_prompt_parquet_with_optional_tau_messages(tmp_path):
    parquet_path = tmp_path / "webgym_hpt_train.parquet"
    pd.DataFrame(
        [
            {
                "prompt_uid": "p-covered",
                "prompt": [{"role": "user", "content": "covered"}],
                "tau_messages": _tau_messages(),
                "data_source": "webgym_hpt",
                "ability": "web_osgym",
                "reward_model": {"style": "webgym_rl"},
                "agent_name": "web_tool_agent",
                "extra_info": {"index": 0},
            },
            {
                "prompt_uid": "p-missing",
                "prompt": [{"role": "user", "content": "missing"}],
                "tau_messages": None,
                "data_source": "webgym_hpt",
                "ability": "web_osgym",
                "reward_model": {"style": "webgym_rl"},
                "agent_name": "web_tool_agent",
                "extra_info": {"index": 1},
            },
            {
                "prompt_uid": "p-empty",
                "prompt": [{"role": "user", "content": "empty"}],
                "tau_messages": [],
                "data_source": "webgym_hpt",
                "ability": "web_osgym",
                "reward_model": {"style": "webgym_rl"},
                "agent_name": "web_tool_agent",
                "extra_info": {"index": 2},
            },
        ]
    ).to_parquet(parquet_path)

    store = HptTauStore.from_parquet(parquet_path, messages_key="tau_messages")

    assert len(store) == 1
    assert store["p-covered"].messages == _tau_messages()
    assert store.get("p-missing") is None
    assert store.get("p-empty") is None


def test_tau_store_loads_json_string_tau_messages_from_unified_parquet(tmp_path):
    parquet_path = tmp_path / "webgym_hpt_train_json_tau.parquet"
    pd.DataFrame(
        [
            {
                "prompt_uid": "p-covered",
                "tau_messages": json.dumps(_tau_messages(), ensure_ascii=False),
            },
            {
                "prompt_uid": "p-empty-string",
                "tau_messages": "",
            },
            {
                "prompt_uid": "p-null",
                "tau_messages": None,
            },
        ]
    ).to_parquet(parquet_path)

    store = HptTauStore.from_parquet(parquet_path, messages_key="tau_messages")

    assert len(store) == 1
    assert store["p-covered"].messages == _tau_messages()
    assert store.get("p-empty-string") is None
    assert store.get("p-null") is None


def test_tau_store_rejects_malformed_json_string_tau_messages(tmp_path):
    parquet_path = tmp_path / "webgym_hpt_bad_json_tau.parquet"
    pd.DataFrame(
        [
            {
                "prompt_uid": "p-bad",
                "tau_messages": "[not valid json",
            }
        ]
    ).to_parquet(parquet_path)

    with pytest.raises(ValueError, match="Invalid JSON tau\\* messages"):
        HptTauStore.from_parquet(parquet_path, messages_key="tau_messages")


def test_tau_store_rejects_duplicate_prompt_uid_even_when_one_tau_is_null(tmp_path):
    parquet_path = tmp_path / "ambiguous_hpt_train.parquet"
    pd.DataFrame(
        [
            {"prompt_uid": "p0", "tau_messages": _tau_messages()},
            {"prompt_uid": "p0", "tau_messages": None},
        ]
    ).to_parquet(parquet_path)

    with pytest.raises(ValueError, match="Duplicate tau\\* prompt_uid"):
        HptTauStore.from_parquet(parquet_path, messages_key="tau_messages")


def test_unified_hpt_parquet_keeps_prompt_uid_through_rlhf_dataset_collate(tmp_path):
    parquet_path = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {
                "prompt_uid": "p0",
                "prompt": [{"role": "user", "content": "Q0"}],
                "tau_messages": _tau_messages(),
                "data_source": "webgym_hpt",
                "ability": "web_osgym",
                "reward_model": {"style": "webgym_rl"},
                "agent_name": "web_tool_agent",
                "extra_info": {"index": 0},
            }
        ]
    ).to_parquet(parquet_path)
    dataset = RLHFDataset(
        data_files=str(parquet_path),
        tokenizer=_TinyChatTokenizer(),
        config=OmegaConf.create(
            {
                "prompt_key": "prompt",
                "max_prompt_length": 128,
                "filter_overlong_prompts": False,
            }
        ),
    )

    batch_dict = next(iter(DataLoader(dataset, batch_size=1, collate_fn=collate_fn)))
    tensors = {key: value for key, value in batch_dict.items() if isinstance(value, torch.Tensor)}
    non_tensors = {key: value for key, value in batch_dict.items() if not isinstance(value, torch.Tensor)}
    data = DataProto.from_dict(tensors=tensors, non_tensors=non_tensors)

    assert data.non_tensor_batch["prompt_uid"].tolist() == ["p0"]
    assert data.non_tensor_batch["raw_prompt"][0] == [{"role": "user", "content": "Q0"}]
    assert data.non_tensor_batch["tau_messages"][0] == _tau_messages()


def test_tau_store_rejects_parquet_missing_required_columns(tmp_path):
    parquet_path = tmp_path / "tau_missing_messages.parquet"
    pd.DataFrame([{"prompt_uid": "p0"}]).to_parquet(parquet_path)

    with pytest.raises(ValueError, match="missing required columns.*tau_messages"):
        HptTauStore.from_parquet(parquet_path)


def test_tau_payload_rejects_missing_assistant_target():
    with pytest.raises(ValueError, match="assistant"):
        HptSftPayload(
            prompt_uid="p-no-target",
            messages=[
                {"role": "system", "content": "S"},
                {"role": "user", "content": "Q"},
                {"role": "tool", "content": "O"},
            ],
        )


def test_tau_adapter_builds_agent_loop_output_with_role_aligned_response_mask():
    payload = HptSftPayload(prompt_uid="p0", messages=_tau_messages())
    output = HptTauToAgentLoopOutputAdapter(tokenizer=_TinyChatTokenizer()).to_agent_loop_output(payload)

    assert output.prompt_ids == [10, 1000 + ord("S"), 11, 20, 1000 + ord("Q"), 21, 30]
    assert output.response_ids == [
        1000 + ord("A"),
        31,
        40,
        1000 + ord("O"),
        41,
        30,
        1000 + ord("B"),
        31,
    ]
    assert output.response_mask == [1, 1, 0, 0, 0, 0, 1, 1]
    assert output.response_logprobs is None
    assert output.reward_score is None
    assert output.extra_fields["hpt_prompt_uid"] == "p0"


def test_tau_adapter_materializes_qwen_reasoning_tool_calls_without_prefix_distortion():
    tokenizer = _QwenReasoningToolTokenizer()
    payload = HptSftPayload(prompt_uid="p-qwen", messages=_qwen_reasoning_tool_tau_messages())

    output = HptTauToAgentLoopOutputAdapter(tokenizer=tokenizer).to_agent_loop_output(payload)

    full_ids = tokenizer.apply_chat_template(payload.messages, tokenize=True, add_generation_prompt=False)
    assert output.prompt_ids + output.response_ids == full_ids
    assert len(output.response_ids) == len(output.response_mask)

    supervised_text = tokenizer.decode(
        [token_id for token_id, keep in zip(output.response_ids, output.response_mask, strict=True) if keep]
    )
    context_text = tokenizer.decode(
        [token_id for token_id, keep in zip(output.response_ids, output.response_mask, strict=True) if not keep]
    )
    assert "I need to select cell A1" in supervised_text
    assert "<function=computer_use>" in supervised_text
    assert '"action": "left_click"' in supervised_text
    assert "The task is complete" in supervised_text
    assert '"action": "terminate"' in supervised_text
    assert "A1 is selected after the click." in context_text


def test_tau_adapter_fail_closed_when_model_template_has_no_safe_assistant_split():
    payload = HptSftPayload(prompt_uid="p-unsafe", messages=_qwen_reasoning_tool_tau_messages())

    with pytest.raises(ValueError, match="safe tau\\* assistant target split"):
        HptTauToAgentLoopOutputAdapter(tokenizer=_UnsafeReasoningToolTokenizer()).to_agent_loop_output(payload)


def test_tau_adapter_uses_processor_expanded_multimodal_tokenization():
    tokenizer = _QwenReasoningToolTokenizer()
    processor = _ExpandingImageProcessor()
    payload = HptSftPayload(prompt_uid="p-qwen-mm", messages=_qwen_reasoning_tool_tau_messages())

    output = HptTauToAgentLoopOutputAdapter(tokenizer=tokenizer, processor=processor).to_agent_loop_output(payload)

    raw_text = processor.apply_chat_template(payload.messages, tokenize=False, add_generation_prompt=False)
    expected_ids = processor(
        text=[raw_text],
        images=output.multi_modal_data["images"],
        return_tensors="pt",
        do_sample_frames=False,
    )["input_ids"][0].tolist()
    materialized_ids = output.prompt_ids + output.response_ids

    assert materialized_ids == expected_ids
    assert materialized_ids.count(processor.image_token_id) == (
        len(output.multi_modal_data["images"]) * processor.image_repeat
    )
    response_image_masks = [
        keep
        for token_id, keep in zip(output.response_ids, output.response_mask, strict=True)
        if token_id == processor.image_token_id
    ]
    assert response_image_masks == [0] * processor.image_repeat


def test_tau_adapter_processor_fast_path_avoids_prefix_image_reprocessing():
    tokenizer = _QwenReasoningToolTokenizer()
    processor = _CountingExpandingImageProcessor()
    payload = HptSftPayload(prompt_uid="p-qwen-mm", messages=_qwen_reasoning_tool_tau_messages())

    output = HptTauToAgentLoopOutputAdapter(tokenizer=tokenizer, processor=processor).to_agent_loop_output(payload)

    assert processor.call_count == 1
    assert output.prompt_ids + output.response_ids == processor(
        text=[processor.apply_chat_template(payload.messages, tokenize=False, add_generation_prompt=False)],
        images=output.multi_modal_data["images"],
        return_tensors="pt",
        do_sample_frames=False,
    )["input_ids"][0].tolist()


def test_tau_adapter_preserves_multimodal_payload_for_existing_materializer():
    image_payload = object()
    payload = HptSftPayload(
        prompt_uid="p-image",
        messages=[
            {"role": "system", "content": "S"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "see"},
                    {"type": "image", "image": image_payload},
                ],
            },
            {"role": "assistant", "content": "A"},
        ],
    )

    output = HptTauToAgentLoopOutputAdapter(tokenizer=_TinyChatTokenizer()).to_agent_loop_output(payload)

    assert output.multi_modal_data == {"images": [image_payload]}


def test_tau_agent_loop_output_materializes_through_existing_dataproto_path():
    payload = HptSftPayload(prompt_uid="p0", messages=_tau_messages())
    output = HptTauToAgentLoopOutputAdapter(tokenizer=_TinyChatTokenizer()).to_agent_loop_output(payload)
    materializer = _TinyAgentLoopMaterializer()

    batch = materializer.materialize_raw_outputs_sync(
        [output],
        {
            "raw_prompt": np.array([payload.messages], dtype=object),
            "uid": np.array(["sft_uid"], dtype=object),
        },
        validate=False,
    )

    assert batch.batch["prompts"].shape == (1, 32)
    assert batch.batch["responses"].shape == (1, 32)
    assert batch.batch["response_mask"][0, : len(output.response_mask)].tolist() == output.response_mask
    assert batch.batch["attention_mask"].shape == (1, 64)
    assert batch.batch["position_ids"].shape == (1, 64)
    assert batch.non_tensor_batch["uid"].tolist() == ["sft_uid"]
    assert "rm_scores" not in batch.batch


def test_tau_materialized_dataproto_passes_consistency_with_realistic_metadata():
    payload = HptSftPayload(prompt_uid="p0", messages=_tau_messages())
    output = HptTauToAgentLoopOutputAdapter(tokenizer=_TinyChatTokenizer()).to_agent_loop_output(payload)
    materializer = _TinyAgentLoopMaterializer()

    batch = materializer.materialize_raw_outputs_sync(
        [output],
        {
            "raw_prompt": np.array([payload.messages], dtype=object),
            "uid": np.array(["sft_uid"], dtype=object),
            "index": np.array([7], dtype=np.int64),
            "agent_name": np.array(["webgym_agent"], dtype=object),
            "extra_info": np.array([{"prompt_uid": payload.prompt_uid}], dtype=object),
        },
        validate=True,
    )

    batch.check_consistency()
    assert len(batch) == 1
    assert set(["prompts", "responses", "response_mask", "input_ids", "attention_mask", "position_ids"]).issubset(
        batch.batch.keys()
    )
    assert batch.non_tensor_batch["uid"].tolist() == ["sft_uid"]
    assert batch.non_tensor_batch["index"].tolist() == [7]
    assert batch.non_tensor_batch["agent_name"].tolist() == ["webgym_agent"]
    assert batch.non_tensor_batch["extra_info"][0]["prompt_uid"] == payload.prompt_uid
    raw_prompt = batch.non_tensor_batch["raw_prompt"][0]
    if isinstance(raw_prompt, np.ndarray):
        raw_prompt = raw_prompt.tolist()
    assert raw_prompt == payload.messages


def test_tau_materialized_dataproto_can_concat_on_existing_dataproto_contract():
    materializer = _TinyAgentLoopMaterializer()
    payloads = [
        HptSftPayload(prompt_uid="p0", messages=_tau_messages()),
        HptSftPayload(prompt_uid="p1", messages=_tau_messages()),
    ]
    batches = []
    for payload in payloads:
        output = HptTauToAgentLoopOutputAdapter(tokenizer=_TinyChatTokenizer()).to_agent_loop_output(payload)
        batches.append(
            materializer.materialize_raw_outputs_sync(
                [output],
                {
                    "raw_prompt": np.array([payload.messages], dtype=object),
                    "uid": np.array([f"sft_{payload.prompt_uid}"], dtype=object),
                    "index": np.array([payload.prompt_uid], dtype=object),
                    "extra_info": np.array([{"prompt_uid": payload.prompt_uid}], dtype=object),
                },
                validate=False,
            )
        )

    concatenated = DataProto.concat(batches)

    concatenated.check_consistency()
    assert len(concatenated) == 2
    assert concatenated.batch["response_mask"].shape == (2, 32)
    assert concatenated.batch["attention_mask"].shape == (2, 64)
    assert concatenated.non_tensor_batch["uid"].tolist() == ["sft_p0", "sft_p1"]
