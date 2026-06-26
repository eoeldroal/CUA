def test_hpt_trainer_metric_summary_parses_step_lines_and_skips_nan(tmp_path):
    from WebOSWorld.diagnostics.summarize_hpt_trainer_metrics import summarize_hpt_trainer_metrics

    log_path = tmp_path / "hpt.log"
    log_path.write_text(
        "\n".join(
            [
                "\x1b[36m(FullyAsyncTrainer pid=1)\x1b[0m step:12 - training/global_step:48.0 - "
                "timing_s/step:100.0 - timing_s/gen:80.0 - fully_async/trainer/idle_ratio:0.8 - "
                "fully_async/processing_time/avg:20.0 - num_turns/mean:10.0 - "
                "response_length/mean:1000.0 - score/env:nan",
                "(FullyAsyncTrainer pid=1) step:13 - training/global_step:52.0 - "
                "timing_s/step:200.0 - timing_s/gen:150.0 - fully_async/trainer/idle_ratio:0.6 - "
                "fully_async/processing_time/avg:40.0 - num_turns/mean:20.0 - "
                "response_length/mean:2000.0 - score/env:nan",
                "(Other pid=2) step:99 - training/global_step:999.0 - timing_s/step:999.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_hpt_trainer_metrics(log_path)

    assert summary["metric_lines"] == 2
    assert summary["step"]["count"] == 2
    assert summary["step"]["min"] == 12.0
    assert summary["step"]["max"] == 13.0
    assert summary["fields"]["timing_s/step"]["p50"] == 150.0
    assert summary["fields"]["timing_s/gen"]["max"] == 150.0
    assert summary["fields"]["fully_async/trainer/idle_ratio"]["p50"] == 0.7
    assert summary["fields"]["num_turns/mean"]["max"] == 20.0
    assert "score/env" not in summary["fields"]
