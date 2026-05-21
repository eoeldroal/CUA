# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import logging
import tempfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

from verl.utils.hdfs_io import copy, makedirs

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_CONTENT = "You are a helpful and harmless assistant."
DEFAULT_USER_CONTENT_PREFIX = (
    "Answer the given question. Reason carefully. If you need external knowledge, use the available "
    "search tool. When you are ready to give the final answer, write it inside <answer> and </answer> "
    "without extra commentary after the closing tag. For example, <answer>Beijing</answer>. Question: "
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_DIR = REPO_ROOT / "data" / "search_r1_processed_direct"


def _process_single_row(row, current_split_name: str, row_index: int, *, system_content: str, user_content_prefix: str):
    question = row.get("question", "")
    user_content = user_content_prefix.rstrip("\n") + question
    prompt = [{"role": "system", "content": system_content}, {"role": "user", "content": user_content}]

    reward_model_data = row.get("reward_model")
    if isinstance(reward_model_data, dict) and "ground_truth" in reward_model_data:
        ground_truth = reward_model_data.get("ground_truth")
    else:
        ground_truth = row.get("golden_answers", [])

    data_source_tagged = "searchR1_" + str(row.get("data_source", ""))
    tools_kwargs = {
        "search": {
            "create_kwargs": {
                "ground_truth": ground_truth,
                "question": question,
                "data_source": data_source_tagged,
            }
        }
    }
    extra_info = {
        "index": row_index,
        "need_tools_kwargs": True,
        "question": question,
        "split": current_split_name,
        "tools_kwargs": tools_kwargs,
    }

    return pd.Series(
        {
            "data_source": data_source_tagged,
            "prompt": prompt,
            "ability": row.get("ability"),
            "reward_model": reward_model_data,
            "extra_info": extra_info,
            "metadata": row.get("metadata"),
            "agent_name": "tool_agent",
        }
    )


def _process_split(hf_repo_id: str, split: str, output_dir: Path, *, system_content: str, user_content_prefix: str) -> Path | None:
    parquet_filename = f"{split}.parquet"
    logger.info("Processing %s split...", split)

    with tempfile.TemporaryDirectory() as tmp_download_dir:
        try:
            local_parquet_filepath = hf_hub_download(
                repo_id=hf_repo_id,
                filename=parquet_filename,
                repo_type="dataset",
                local_dir=tmp_download_dir,
                local_dir_use_symlinks=False,
            )
            df_raw = pd.read_parquet(local_parquet_filepath)
            logger.info("Loaded %d rows from %s", len(df_raw), parquet_filename)

            def apply_process_row(row, split_name=split):
                return _process_single_row(
                    row,
                    current_split_name=split_name,
                    row_index=row.name,
                    system_content=system_content,
                    user_content_prefix=user_content_prefix,
                )

            df_processed = df_raw.apply(apply_process_row, axis=1)
            output_file_path = output_dir / parquet_filename
            df_processed.to_parquet(output_file_path, index=False)
            logger.info("Saved %d processed rows to %s", len(df_processed), output_file_path)
            return output_file_path
        except EntryNotFoundError:
            logger.warning("%s not found in repository %s", parquet_filename, hf_repo_id)
            return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Search-R1 from Hugging Face, process it, and save to Parquet.")
    parser.add_argument("--hf-repo-id", default="PeterJinGo/nq_hotpotqa_train", help="Hugging Face dataset repository ID.")
    parser.add_argument(
        "--local-dir",
        default=str(DEFAULT_LOCAL_DIR),
        help="Local directory to save the processed Parquet files.",
    )
    parser.add_argument("--hdfs-dir", default=None, help="Optional HDFS directory to copy the Parquet files to.")
    parser.add_argument("--system-content", default=DEFAULT_SYSTEM_CONTENT, help="System prompt content.")
    parser.add_argument("--user-content-prefix", default=DEFAULT_USER_CONTENT_PREFIX, help="User prompt prefix.")
    args = parser.parse_args()

    local_save_dir = Path(args.local_dir).expanduser().resolve()
    local_save_dir.mkdir(parents=True, exist_ok=True)

    processed_files = []
    for split in ("train", "test"):
        output_path = _process_split(
            args.hf_repo_id,
            split,
            local_save_dir,
            system_content=args.system_content,
            user_content_prefix=args.user_content_prefix,
        )
        if output_path is not None:
            processed_files.append(output_path)

    if not processed_files:
        logger.warning("No data was processed or saved.")
        return

    logger.info("Successfully processed %d files to %s", len(processed_files), local_save_dir)

    if args.hdfs_dir:
        try:
            makedirs(args.hdfs_dir)
            copy(src=str(local_save_dir), dst=args.hdfs_dir)
            logger.info("Successfully copied files to HDFS: %s", args.hdfs_dir)
        except Exception as exc:  # pragma: no cover - runtime environment dependent
            logger.error("Error copying files to HDFS: %s", exc)


if __name__ == "__main__":
    main()
