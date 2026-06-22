# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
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
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Search-R1 retrieval assets from Hugging Face.")
    parser.add_argument("--index-repo-id", default="PeterJinGo/wiki-18-e5-index", help="Index dataset repository ID.")
    parser.add_argument("--corpus-repo-id", default="PeterJinGo/wiki-18-corpus", help="Corpus dataset repository ID.")
    parser.add_argument("--save-path", required=True, help="Local directory to save files.")
    args = parser.parse_args()

    save_path = Path(args.save_path).expanduser().resolve()
    save_path.mkdir(parents=True, exist_ok=True)

    for filename in ("part_aa", "part_ab"):
        hf_hub_download(
            repo_id=args.index_repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(save_path),
        )

    hf_hub_download(
        repo_id=args.corpus_repo_id,
        filename="wiki-18.jsonl.gz",
        repo_type="dataset",
        local_dir=str(save_path),
    )


if __name__ == "__main__":
    main()
