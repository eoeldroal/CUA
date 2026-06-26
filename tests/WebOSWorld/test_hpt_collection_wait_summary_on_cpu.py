def test_hpt_collection_wait_summary_parses_collection_lines_and_ignores_partial_lines(tmp_path):
    from WebOSWorld.diagnostics.summarize_hpt_collection_waits import summarize_hpt_collection_waits

    log_path = tmp_path / "hpt.log"
    log_path.write_text(
        "\n".join(
            [
                "\x1b[36m(FullyAsyncTrainer pid=1)\x1b[0m "
                "[FullyAsyncTrainer] Loop collection completed: 4/4 samples, "
                "total wait time: 10.50 seconds. mq_len: 0",
                "(FullyAsyncTrainer pid=1) [FullyAsyncTrainer] Loop collection completed: "
                "3/4 samples, total wait time: 20.00 seconds. mq_len: 2",
                "(Other pid=2) [FullyAsyncTrainer] Loop collection completed: "
                "4/4 samples, total wait time: 999.00 seconds. mq_len: 0",
                "(FullyAsyncTrainer pid=1) unrelated line",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_hpt_collection_waits(log_path)

    assert summary["collection_lines"] == 2
    assert summary["completed_samples"]["count"] == 2
    assert summary["completed_samples"]["min"] == 3.0
    assert summary["completed_samples"]["max"] == 4.0
    assert summary["required_samples"]["p50"] == 4.0
    assert summary["wait_seconds"]["p50"] == 15.25
    assert summary["wait_seconds"]["max"] == 20.0
    assert summary["mq_len"]["max"] == 2.0
    assert summary["completion_fraction"]["min"] == 0.75
