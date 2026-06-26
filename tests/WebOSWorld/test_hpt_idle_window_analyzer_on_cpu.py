import json


def _write_gpu_log(path):
    path.write_text(
        "\n".join(
            [
                "100000",
                "4,0,1000",
                "5,0,1000",
                "---",
                "101000",
                "4,0,1000",
                "5,0,1000",
                "---",
                "102000",
                "4,0,1000",
                "5,0,1000",
                "---",
                "103000",
                "4,42,1000",
                "5,0,1000",
                "---",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _trace_line(ts, stage, **payload):
    return "[ROLLOUT_TRACE] " + json.dumps(
        {"event": "rollout_phase", "ts": ts, "stage": stage, **payload},
        sort_keys=True,
    )


def test_hpt_idle_window_analyzer_joins_idle_windows_with_phase_traces(tmp_path):
    from WebOSWorld.diagnostics.analyze_hpt_idle_windows import analyze

    gpu_log = tmp_path / "gpu.log"
    run_log = tmp_path / "run.log"
    _write_gpu_log(gpu_log)
    run_log.write_text(
        "\n".join(
            [
                _trace_line(100.2, "llm_manager.remote_generate_begin", request_instance_id="r1"),
                _trace_line(101.6, "llm_manager.remote_generate_done", request_instance_id="r1"),
                _trace_line(102.0, "web_tool.action_http_begin", tool_request_id=7),
                _trace_line(102.5, "web_tool.action_http_done", tool_request_id=7),
                _trace_line(101.9, "web_agent.generation_input_build_done", elapsed_ms=200.0),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = analyze(
        log_path=run_log,
        gpu_log_path=gpu_log,
        gpu_ids={4, 5},
        min_idle_seconds=2.0,
        trim_to_log_time=False,
    )

    assert summary["all_zero_windows"]["count"] == 1
    assert summary["all_zero_windows"]["duration_s"]["max"] == 2.0
    assert summary["phase_intervals"]["remote_generate"]["count"] == 1
    assert summary["phase_intervals"]["action_http"]["count"] == 1
    assert summary["phase_intervals"]["prompt_build"]["count"] == 1
    assert summary["phase_overlap"]["remote_generate"]["windows_with_overlap"] == 1
    assert summary["phase_overlap"]["action_http"]["windows_with_overlap"] == 1
    assert summary["phase_overlap"]["prompt_build"]["windows_with_overlap"] == 1
