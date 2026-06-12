from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from verl.experimental.fully_async_policy.hpt_payload import (
    HptSftPayload,
    HptTauStore,
    HptTauToAgentLoopOutputAdapter,
)
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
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
