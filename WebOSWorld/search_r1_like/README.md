# Search-R1 in WebOSWorld

This directory vendors the minimal Search-R1 multi-turn experiment scaffold into
`WebOSWorld/` so the experiment can be run without depending on the original
`examples/sglang_multiturn/search_r1_like/` paths.

Included pieces:

- `config/search_multiturn_grpo.yaml`: local Hydra config with
  `default_agent_loop=tool_agent`
- `preprocess_search_r1_dataset.py`: dataset preprocessing for Search-R1-style QA
- `setup_search_r1_assets.sh`: download student/teacher models, QA data, and retriever assets
- `run_qwen2.5-3b_instruct_search_multiturn.sh`: single-node training launcher
- `run_qwen3_search_async_skd.sh`: Async-SKD launcher with student `Qwen3-1.7B`
  and teacher `Qwen3-8B`
- `run_qwen3_search_on_policy_kd.sh`: on-policy KD launcher with the same model pair
- `local_dense_retriever/`: local retriever download/server helpers

Shared tool configs live under:

- `WebOSWorld/config/tool_config/search_r1_tool_config.yaml`
- `WebOSWorld/config/tool_config/search_r1_mcp_tool_config.yaml`

## Typical flow

1. Download models, Search-R1 QA data, and retriever assets:

```bash
bash WebOSWorld/search_r1_like/setup_search_r1_assets.sh
```

2. Preprocess only the dataset again if you need to refresh it:

```bash
python WebOSWorld/search_r1_like/preprocess_search_r1_dataset.py
```

3. Download retriever assets manually if you want to skip the all-in-one setup:

```bash
python WebOSWorld/search_r1_like/local_dense_retriever/download.py \
  --save-path /path/to/search_r1_retriever
cat /path/to/search_r1_retriever/part_* > /path/to/search_r1_retriever/e5_Flat.index
gzip -d /path/to/search_r1_retriever/wiki-18.jsonl.gz
```

4. Launch the retrieval server:

```bash
bash WebOSWorld/search_r1_like/run_local_retrieval_server.sh
```

5. Run the base GRPO-style training:

```bash
bash WebOSWorld/search_r1_like/run_qwen2.5-3b_instruct_search_multiturn.sh
```

6. Run distillation experiments:

```bash
bash WebOSWorld/search_r1_like/run_qwen3_search_async_skd.sh
bash WebOSWorld/search_r1_like/run_qwen3_search_on_policy_kd.sh
```

## Notes

- The local tool config reads `SEARCH_R1_RETRIEVAL_URL` from the environment.
- The MCP tool config reads `VERL_MCP_SERVER_CONFIG` from the environment.
- The preprocessed dataset now writes `agent_name=tool_agent` explicitly so the
  rollout path does not silently fall back to `single_turn_agent`.
- Reward scoring is configured through `SCORING_MODE` with only two supported
  values:
  - `em`
  - `llm_judge`
- `llm_judge` uses `gpt-5.4-mini` and reads `OPENAI_API_KEY` (and optionally
  `OPENAI_BASE_URL`) from `WebOSWorld/search_r1_like/.env`.
- Start by copying `.env.example` to `.env`:

```bash
cp WebOSWorld/search_r1_like/.env.example WebOSWorld/search_r1_like/.env
```
