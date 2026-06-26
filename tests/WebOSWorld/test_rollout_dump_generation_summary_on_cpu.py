import json


def _write_trajectory(path, generations):
    path.parent.mkdir(parents=True)
    rows = [
        {
            "event_type": "initial_observation",
            "task_id": "task-a",
            "sample_uid": "index_1",
        }
    ]
    for turn, generation in enumerate(generations, start=1):
        rows.append(
            {
                "event_type": "assistant_turn",
                "task_id": "task-a",
                "sample_uid": "index_1",
                "assistant_turn": turn,
                "generation": generation,
            }
        )
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_rollout_dump_generation_summary_reports_remote_timing_and_input_shape(tmp_path):
    from WebOSWorld.diagnostics.summarize_rollout_dump import summarize_rollout_dump

    _write_trajectory(
        tmp_path / "step_1" / "task_a___index_1___1" / "trajectory.jsonl",
        [
            {
                "image_count": 1,
                "response_token_count": 100,
                "prompt_token_count": 900,
                "remote_generate_ms": 1000.0,
                "remote_generate_chunk_count": 1,
                "partial_rollout_resume_count": 0,
                "stop_reason": "stop",
            },
            {
                "image_count": 3,
                "response_token_count": 300,
                "prompt_token_count": 920,
                "remote_generate_ms": 2500.0,
                "remote_generate_chunk_count": 2,
                "partial_rollout_resume_count": 1,
                "stop_reason": "stop",
            },
        ],
    )
    _write_trajectory(
        tmp_path / "step_2" / "task_b___index_2___2" / "trajectory.jsonl",
        [
            {
                "image_count": 5,
                "response_token_count": 800,
                "prompt_token_count": 950,
                "remote_generate_ms": None,
                "partial_rollout_resume_count": 0,
                "stop_reason": "length",
            }
        ],
    )

    summary = summarize_rollout_dump(tmp_path)

    assert summary["trajectory_files"] == 2
    assert summary["assistant_turns"] == 3
    assert summary["remote_generate_ms"]["count"] == 2
    assert summary["remote_generate_ms"]["null_count"] == 1
    assert summary["remote_generate_ms"]["p50"] == 1750.0
    assert summary["remote_generate_ms"]["max"] == 2500.0
    assert summary["image_count"]["max"] == 5
    assert summary["response_token_count"]["p90"] == 700.0
    assert summary["remote_generate_chunk_count"]["max"] == 2
    assert summary["partial_rollout_resume_count"]["max"] == 1
    assert summary["stop_reasons"] == {"stop": 2, "length": 1}

