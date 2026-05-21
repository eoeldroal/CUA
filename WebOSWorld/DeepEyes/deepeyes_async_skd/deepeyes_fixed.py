import logging
import os
import re
import copy
from io import BytesIO
from typing import Any, Sequence

import numpy as np
from omegaconf import ListConfig, OmegaConf
from PIL import Image

from WebOSWorld.DeepEyes.deepeyes_common.judge import judge_deepeyes_answer
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.dataset.rl_dataset import RLHFDataset

logger = logging.getLogger(__name__)

DEEPEYES_AGENT_NAME = os.environ.get("DEEPEYES_AGENT_NAME", "tool_agent")


class CustomRLHFDataset(RLHFDataset):
    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        if not isinstance(data_files, list | ListConfig):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_samples = max_samples
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.image_patch_size = config.get("image_patch_size", 14)
        self.max_prompt_length = config.get("max_prompt_length", 1024)
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.return_full_prompt = config.get("return_full_prompt", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)
        self.apply_chat_template_kwargs = config.get("apply_chat_template_kwargs", {})

        self.tool_config_path = config.get("tool_config_path", None)
        self.system_prompt_path = config.get("system_prompt_path", None)
        self.runtime_system_prompt = self._load_runtime_system_prompt()
        self.tool_schemas = self._load_lightweight_tool_schemas(self.tool_config_path)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count()) if self.num_workers is not None else None
        self.use_shm = config.get("use_shm", False)
        self.chat_template_func = config.get("chat_template_func", None)
        self.need_tools_kwargs = config.get("need_tools_kwargs", False)
        self.filter_prompts = config.get("filter_prompts", True)
        self.serialize_dataset = False
        self.return_multi_modal_inputs = config.get("return_multi_modal_inputs", True)
        self.shuffle = config.get("shuffle", False)
        self.seed = config.get("seed")
        self.negative_prompt_key = config.get("negative_prompt_key", "negative_prompt")

        self._download()
        self._read_files_and_tokenize()

    @staticmethod
    def _load_lightweight_tool_schemas(tool_config_path):
        if not tool_config_path:
            return None

        tool_cfg = OmegaConf.load(tool_config_path)
        lightweight_tool_schemas = []
        for tool_entry in tool_cfg.tools:
            tool_schema_cfg = tool_entry.get("tool_schema", None)
            if tool_schema_cfg is None:
                continue
            schema_dict = OmegaConf.to_container(tool_schema_cfg, resolve=True)
            lightweight_tool_schemas.append(
                OpenAIFunctionToolSchema.model_validate(schema_dict).model_dump(
                    exclude_unset=True, exclude_none=True
                )
            )
        return lightweight_tool_schemas

    @staticmethod
    def _base_system_prompt() -> str:
        return (
            "You are a helpful assistant. You can call functions to assist with the user query. "
            "Important: You must call only one function at a time. After each function call, "
            "wait for the execution result before making the next function call if needed."
        )

    def _sanitize_prompt_messages(self, prompt_messages):
        if not isinstance(prompt_messages, list) or not prompt_messages:
            raise TypeError(f"Expected prompt messages as a non-empty list, got {type(prompt_messages)}")

        user_content = None
        for message in prompt_messages:
            if isinstance(message, dict) and message.get("role") == "user":
                user_content = message.get("content")
                break

        if user_content is None and len(prompt_messages) > 1 and isinstance(prompt_messages[1], dict):
            user_content = prompt_messages[1].get("content")

        if user_content is None:
            raise ValueError("Failed to locate user content in deepeyes prompt messages")

        return [
            {"role": "system", "content": self._base_system_prompt()},
            {"role": "user", "content": user_content},
        ]

    def _build_messages(self, example: dict, key: str):
        sanitized_example = copy.deepcopy(example)
        sanitized_example[key] = self._sanitize_prompt_messages(example[key])
        return RLHFDataset._build_messages(self, sanitized_example, key=key)

    def __getitem__(self, item):
        original_row = self.dataframe[item]
        row_dict = super().__getitem__(item)
        images = original_row.get(self.image_key, None) or []
        if images:
            first_image = images[0]
            if isinstance(first_image, dict) and "bytes" in first_image:
                image = Image.open(BytesIO(first_image["bytes"])).convert("RGB")
                row_dict["tools_kwargs"] = {
                    "image_zoom_in_tool": {
                        "create_kwargs": {"image": image},
                    }
                }
        row_dict["agent_name"] = DEEPEYES_AGENT_NAME
        return row_dict


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    del data_source

    is_format_error = False

    if solution_str.count("<think>") != solution_str.count("</think>"):
        is_format_error = True

    answer_text = ""
    predict_no_think = (
        solution_str.split("</think>")[-1].strip() if "</think>" in solution_str else solution_str.strip()
    )

    if predict_no_think.count("<answer>") != predict_no_think.count("</answer>"):
        is_format_error = True

    answer_match = re.search(r"<answer>(.*?)</answer>", predict_no_think, re.DOTALL)
    if answer_match:
        answer_text = answer_match.group(1).strip()
    else:
        is_format_error = True
        tool_response_match = re.search(
            r"</tool_response>\s*assistant\s*\n(.*?)$",
            predict_no_think,
            re.DOTALL | re.MULTILINE,
        )
        if tool_response_match:
            answer_text = tool_response_match.group(1).strip()
        elif "</think>" in solution_str:
            remaining_content = predict_no_think
            remaining_content = re.sub(r"<tool_call>.*?</tool_call>", "", remaining_content, flags=re.DOTALL)
            remaining_content = re.sub(r"<tool_response>.*?</tool_response>", "", remaining_content, flags=re.DOTALL)
            remaining_content = re.sub(r"\b(user|assistant)\b", "", remaining_content)
            answer_text = remaining_content.strip()
        else:
            answer_text = solution_str.strip()

    answer_text = answer_text.strip()
    if not answer_text:
        is_format_error = True
        answer_text = solution_str.strip()

    question_text = extra_info.get("question", "") if extra_info else ""

    verdict = judge_deepeyes_answer(
        question=question_text,
        ground_truth=str(ground_truth),
        answer_text=answer_text,
    )
    acc_reward = 1.0 if verdict.judgement == "CORRECT" else 0.0

    if len(answer_text) >= 1000:
        acc_reward = 0.0
        is_format_error = True

    has_tool_usage = bool(
        re.search(r"<tool_call>.*?</tool_call>", solution_str, re.DOTALL)
        or re.search(r"<tool_response>.*?</tool_response>", solution_str, re.DOTALL)
    )
    tool_reward = 1.0 if has_tool_usage and acc_reward > 0.5 else 0.0
    format_reward = -1.0 if is_format_error else 0.0

    return 0.8 * acc_reward + 0.2 * format_reward + 1.2 * tool_reward


def merge_webgym_reward_extra_info(base: dict[str, Any] | None, patch: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(base or {})
    if isinstance(patch, dict):
        merged.update(patch)
    return merged


def pack_webgym_reward_extra_infos(
    reward_extra_infos: Sequence[dict[str, Any] | None],
    *,
    template_non_tensor_batch: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    template_non_tensor_batch = template_non_tensor_batch or {}
    reward_extra_keys = sorted(
        {
            key
            for reward_extra_info in reward_extra_infos
            if isinstance(reward_extra_info, dict)
            for key in reward_extra_info
        }
    )
    non_tensor_batch: dict[str, np.ndarray] = {}
    for key in reward_extra_keys:
        existing_value = template_non_tensor_batch.get(key)
        target_dtype = existing_value.dtype if isinstance(existing_value, np.ndarray) else object
        non_tensor_batch[key] = np.array(
            [info.get(key) if isinstance(info, dict) else None for info in reward_extra_infos],
            dtype=target_dtype,
        )
    return non_tensor_batch, reward_extra_keys
