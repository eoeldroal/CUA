from __future__ import annotations

import asyncio
import gzip
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import ray
from omegaconf import OmegaConf

from WebOSWorld.search_r1_like import reward_fn_search_r1 as reward_mod
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.utils.dataset.rl_dataset import RLHFDataset


ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = ROOT / "WebOSWorld" / "search_r1_like" / "setup_search_r1_assets.sh"


class _TinyTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kwargs):
        text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        if tokenize:
            token_count = max(1, len(text.split()))
            return list(range(token_count))
        return text


class _RetrievalHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = json.loads(body.decode("utf-8"))
        queries = payload["queries"]
        topk = int(payload.get("topk", 3))

        response_payload = {
            "result": [
                [
                    {
                        "document": {
                            "contents": f"{query} title {rank}\n{query} supporting passage {rank}",
                        }
                    }
                    for rank in range(topk)
                ]
                for query in queries
            ]
        }
        encoded = json.dumps(response_payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):  # noqa: A003
        return


def _make_raw_search_r1_fixture(fixture_dir: Path) -> None:
    import pandas as pd

    fixture_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = [
        {
            "question": "What is the capital of France?",
            "reward_model": {"ground_truth": {"target": ["Paris"]}},
            "data_source": "nq",
            "ability": "qa",
            "metadata": {"example_id": "train-0"},
        }
    ]
    pd.DataFrame(raw_rows).to_parquet(fixture_dir / "train.parquet", index=False)
    pd.DataFrame(raw_rows).to_parquet(fixture_dir / "test.parquet", index=False)
    (fixture_dir / "part_aa").write_bytes(b"chunk-a")
    (fixture_dir / "part_ab").write_bytes(b"chunk-b")
    with gzip.open(fixture_dir / "wiki-18.jsonl.gz", "wb") as fh:
        fh.write(b'{"id": 1, "title": "Paris", "text": "Paris is the capital of France."}\n')


def _write_sitecustomize(site_dir: Path, fixture_dir: Path) -> None:
    site_dir.mkdir(parents=True, exist_ok=True)
    sitecustomize = site_dir / "sitecustomize.py"
    sitecustomize.write_text(
        textwrap.dedent(
            f"""\
            import shutil
            from pathlib import Path

            import huggingface_hub

            _FIXTURE_DIR = Path({str(fixture_dir)!r})

            def _patched_snapshot_download(repo_id, repo_type=None, local_dir=None, **kwargs):
                dst_dir = Path(local_dir)
                dst_dir.mkdir(parents=True, exist_ok=True)
                (dst_dir / "config.json").write_text('{{"model_type": "qwen"}}', encoding="utf-8")
                return str(dst_dir)

            def _patched_hf_hub_download(repo_id, filename, repo_type=None, local_dir=None, **kwargs):
                src = _FIXTURE_DIR / filename
                if not src.exists():
                    raise FileNotFoundError(f"fixture missing for {{filename}}: {{src}}")
                dst_dir = Path(local_dir or _FIXTURE_DIR / "downloads")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / filename
                shutil.copy2(src, dst)
                return str(dst)

            huggingface_hub.snapshot_download = _patched_snapshot_download
            huggingface_hub.hf_hub_download = _patched_hf_hub_download
            """
        ),
        encoding="utf-8",
    )


def _start_retrieval_server() -> tuple[ThreadingHTTPServer, str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    server = ThreadingHTTPServer(("127.0.0.1", port), _RetrievalHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/retrieve"


@pytest.mark.asyncio
async def test_search_r1_pipeline_smoke_setup_to_dataset_to_tool_to_reward(tmp_path: Path, monkeypatch):
    fixture_dir = tmp_path / "fixtures"
    _make_raw_search_r1_fixture(fixture_dir)
    site_dir = tmp_path / "sitecustomize"
    _write_sitecustomize(site_dir, fixture_dir)

    student_dir = tmp_path / "student_model"
    teacher_dir = tmp_path / "teacher_model"
    search_data_dir = tmp_path / "processed_data"
    retriever_dir = tmp_path / "retriever_data"

    env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": f"{ROOT}:{site_dir}",
        "STUDENT_MODEL_DIR": str(student_dir),
        "TEACHER_MODEL_DIR": str(teacher_dir),
        "SEARCH_DATA_DIR": str(search_data_dir),
        "RETRIEVER_DATA_DIR": str(retriever_dir),
    }

    setup_result = subprocess.run(
        ["bash", str(SETUP_SCRIPT)],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert setup_result.returncode == 0, setup_result.stderr

    assert (student_dir / "config.json").is_file()
    assert (teacher_dir / "config.json").is_file()
    assert (search_data_dir / "train.parquet").is_file()
    assert (search_data_dir / "test.parquet").is_file()
    assert (retriever_dir / "e5_Flat.index").read_bytes() == b"chunk-achunk-b"
    assert (retriever_dir / "wiki-18.jsonl").read_text(encoding="utf-8").strip()

    server, retrieval_url = _start_retrieval_server()
    try:
        monkeypatch.setenv("SEARCH_R1_RETRIEVAL_URL", retrieval_url)
        tool_config = tmp_path / "search_tool_config.yaml"
        tool_config.write_text(
            textwrap.dedent(
                """\
                tools:
                  - class_name: verl.tools.search_tool.SearchTool
                    config:
                      retrieval_service_url: ${oc.env:SEARCH_R1_RETRIEVAL_URL}
                      num_workers: 1
                      rate_limit: 1
                      timeout: 5
                      type: native
                    tool_schema:
                      type: function
                      function:
                        name: search
                        description: Searches the web for relevant information based on the given query.
                        parameters:
                          type: object
                          properties:
                            query_list:
                              type: array
                              items:
                                type: string
                          required:
                            - query_list
                """
            ),
            encoding="utf-8",
        )

        dataset_config = OmegaConf.create(
            {
                "prompt_key": "prompt",
                "max_prompt_length": 1024,
                "return_raw_chat": True,
                "filter_overlong_prompts": False,
                "filter_prompts": True,
                "use_shm": False,
                "tool_config_path": str(tool_config),
            }
        )
        dataset = RLHFDataset(
            data_files=str(search_data_dir / "train.parquet"),
            tokenizer=_TinyTokenizer(),
            config=dataset_config,
        )
        assert len(dataset) == 1
        sample = dataset[0]
        assert sample["data_source"] == "searchR1_nq"
        assert sample["tools_kwargs"]["search"]["create_kwargs"]["question"] == "What is the capital of France?"
        assert sample["raw_prompt"][0]["role"] == "system"

        if ray.is_initialized():
            ray.shutdown()
        ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=2)
        try:
            tools = initialize_tools_from_config(str(tool_config))
            assert len(tools) == 1
            tool = tools[0]

            instance_id, creation_response = await tool.create(
                create_kwargs=sample["tools_kwargs"]["search"]["create_kwargs"]
            )
            assert instance_id
            assert creation_response.text is None

            tool_response, step_reward, metrics = await tool.execute(
                instance_id,
                {"query_list": ["capital of france"]},
            )
            assert step_reward == 0.0
            assert metrics["status"] == "success"
            assert metrics["query_count"] == 1
            payload = json.loads(tool_response.text)
            assert "capital of france supporting passage" in payload["result"]

            recorded_rewards = await tool.calc_reward(instance_id)
            assert len(recorded_rewards) == 1
            await tool.release(instance_id)
        finally:
            ray.shutdown()

        em_score = await reward_mod.compute_score(
            data_source=sample["data_source"],
            solution_str="reasoning\n<answer>Paris</answer>",
            ground_truth={"target": ["Paris"]},
            extra_info=sample["extra_info"],
            scoring_mode="em",
        )
        assert em_score == 1.0
    finally:
        server.shutdown()
        server.server_close()
