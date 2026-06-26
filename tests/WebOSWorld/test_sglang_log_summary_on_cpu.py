def test_sglang_log_summary_reports_prefill_decode_and_qwenvl_perf(tmp_path):
    from WebOSWorld.diagnostics.summarize_sglang_log import summarize_sglang_log

    log_path = tmp_path / "sglang.nohup.out"
    log_path.write_text(
        "\n".join(
            [
                "[2026-06-26 15:59:23 DP1] Prefill batch, #new-seq: 1, "
                "#new-token: 16384, #cached-token: 0, full token usage: 0.02, "
                "mamba usage: 0.00, #running-req: 0, #queue-req: 0, "
                "#pending-token: 41089, cuda graph: False, input throughput (token/s): 8192.00",
                "[2026-06-26 15:59:24 DP2] Prefill batch, #new-seq: 1, "
                "#new-token: 8192, #cached-token: 0, full token usage: 0.01, "
                "mamba usage: 0.00, #running-req: 0, #queue-req: 2, "
                "#pending-token: 0, cuda graph: False, input throughput (token/s): 4096.00",
                "[2026-06-26 15:59:24 DP6] Decode batch, #running-req: 1, "
                "#full token: 82334, full token usage: 0.04, mamba num: 2, "
                "mamba usage: 0.00, cuda graph: True, gen throughput (token/s): 67.55, #queue-req: 0",
                "[2026-06-26 15:59:25 DP7] Decode batch, #running-req: 1, "
                "#full token: 80975, full token usage: 0.04, mamba num: 2, "
                "mamba usage: 0.00, cuda graph: True, gen throughput (token/s): 3.23, #queue-req: 1",
                "[2026-06-26 15:59:26] [QwenVLProcessor Perf] "
                "rid='abc', load_time: 17.99 ms, preprocess_time: 0.01 ms, "
                "process_time: 1280.92 ms, get_rope_index_time: 72.29 ms, total_time: 1371.21 ms",
                "[2026-06-26 15:59:27] [QwenVLProcessor Perf] "
                "rid='def', load_time: 12.00 ms, preprocess_time: 0.00 ms, "
                "process_time: 1000.00 ms, get_rope_index_time: 50.00 ms, total_time: 1062.00 ms",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_sglang_log(log_path)

    assert summary["prefill"]["count"] == 2
    assert summary["prefill"]["queue_req_nonzero"] == 1
    assert summary["prefill"]["estimated_ms"]["p50"] == 2000.0
    assert summary["prefill"]["pending_tokens"]["max"] == 41089
    assert summary["decode"]["count"] == 2
    assert summary["decode"]["queue_req_nonzero"] == 1
    assert summary["decode"]["gen_throughput"]["p50"] == 35.39
    assert summary["qwen_vl_processor"]["count"] == 2
    assert summary["qwen_vl_processor"]["total_ms"]["max"] == 1371.21
