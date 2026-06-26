import json

import pytest


def _trace_payloads(stdout: str) -> list[dict]:
    payloads = []
    for line in stdout.splitlines():
        if not line.startswith("[ROLLOUT_TRACE] "):
            continue
        payloads.append(json.loads(line.removeprefix("[ROLLOUT_TRACE] ")))
    return payloads


def test_rollout_phase_trace_is_disabled_by_default(monkeypatch, capsys):
    from verl.utils.rollout_phase_trace import trace_rollout_phase

    monkeypatch.delenv("VERL_ROLLOUT_TRACE", raising=False)

    trace_rollout_phase("unit.disabled", request_id="r1")

    assert _trace_payloads(capsys.readouterr().out) == []


def test_rollout_phase_trace_emits_parseable_sanitized_payload(monkeypatch, capsys):
    from verl.utils.rollout_phase_trace import trace_rollout_phase

    monkeypatch.setenv("VERL_ROLLOUT_TRACE", "1")

    trace_rollout_phase(
        "unit.enabled",
        request_id="r1",
        elapsed_ms=12.3,
        image_count=4,
        token_window=[1, 2, 3],
        raw_image_bytes=b"do-not-log",
    )

    payloads = _trace_payloads(capsys.readouterr().out)
    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["event"] == "rollout_phase"
    assert payload["stage"] == "unit.enabled"
    assert payload["request_id"] == "r1"
    assert payload["elapsed_ms"] == 12.3
    assert payload["image_count"] == 4
    assert payload["token_window"] == [1, 2, 3]
    assert "raw_image_bytes" not in payload
    assert "mono_ns" in payload
    assert "pid" in payload
    assert "ts" in payload


def test_rollout_phase_trace_level_filters_higher_detail(monkeypatch, capsys):
    from verl.utils.rollout_phase_trace import trace_rollout_phase

    monkeypatch.setenv("VERL_ROLLOUT_TRACE", "1")

    trace_rollout_phase("unit.level1", level=1)
    trace_rollout_phase("unit.level2", level=2)

    payloads = _trace_payloads(capsys.readouterr().out)
    assert [payload["stage"] for payload in payloads] == ["unit.level1"]


def test_rollout_phase_trace_level2_emits_higher_detail(monkeypatch, capsys):
    from verl.utils.rollout_phase_trace import trace_rollout_phase

    monkeypatch.setenv("VERL_ROLLOUT_TRACE", "2")

    trace_rollout_phase("unit.level2", level=2)

    payloads = _trace_payloads(capsys.readouterr().out)
    assert [payload["stage"] for payload in payloads] == ["unit.level2"]


def test_qwenvl_processor_debug_requires_explicit_rollout_trace_opt_in(monkeypatch):
    from verl.utils.rollout_phase_trace import should_enable_qwenvl_processor_debug

    monkeypatch.setenv("VERL_ROLLOUT_TRACE", "1")
    monkeypatch.delenv("VERL_ROLLOUT_TRACE_QWENVL_DEBUG", raising=False)
    assert not should_enable_qwenvl_processor_debug()

    monkeypatch.setenv("VERL_ROLLOUT_TRACE_QWENVL_DEBUG", "1")
    assert should_enable_qwenvl_processor_debug()

    monkeypatch.setenv("VERL_ROLLOUT_TRACE", "0")
    assert not should_enable_qwenvl_processor_debug()


class _AsyncRemoteMethod:
    def __init__(self, fn):
        self._fn = fn

    async def remote(self, **kwargs):
        return await self._fn(**kwargs)


class _SyncRemoteMethod:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, **kwargs):
        return self._fn(**kwargs)


@pytest.mark.asyncio
async def test_llm_server_manager_trace_uses_remote_request_instance_as_join_key(monkeypatch, capsys):
    from omegaconf import OmegaConf

    from verl.experimental.agent_loop.agent_loop import AsyncLLMServerManager
    from verl.workers.rollout.replica import TokenOutput

    class _FakeLoadBalancer:
        def __init__(self):
            self.acquire_server = _AsyncRemoteMethod(self._acquire_server)
            self.release_server = _SyncRemoteMethod(self._release_server)
            self.released = []

        async def _acquire_server(self, *, request_id):
            assert request_id == "sticky-request"
            return "server-0"

        def _release_server(self, *, server_id):
            self.released.append(server_id)

    class _FakeServer:
        def __init__(self):
            self.generate = _AsyncRemoteMethod(self._generate)
            self.calls = []

        async def _generate(self, **kwargs):
            self.calls.append(kwargs)
            return TokenOutput(token_ids=[7, 8], log_probs=[-0.1, -0.2], extra_fields={"global_steps": 3})

    monkeypatch.setenv("VERL_ROLLOUT_TRACE", "1")
    server = _FakeServer()
    load_balancer = _FakeLoadBalancer()
    manager = AsyncLLMServerManager(
        config=OmegaConf.create({}),
        servers=[("server-0", server)],
        load_balancer_handle=load_balancer,
    )

    output = await manager.generate(
        "sticky-request",
        prompt_ids=[1, 2, 3],
        sampling_params={"temperature": 0.0},
        image_data=["image-1"],
    )

    assert load_balancer.released == ["server-0"]
    assert len(server.calls) == 1
    remote_call = server.calls[0]
    assert remote_call["request_id"] == output.extra_fields["rollout_request_instance_id"]
    assert remote_call["request_id"] != "sticky-request"
    assert output.extra_fields["rollout_request_id"] == "sticky-request"
    assert output.extra_fields["rollout_server_id"] == "server-0"
    assert output.extra_fields["rollout_prompt_token_count"] == 3
    assert output.extra_fields["rollout_image_count"] == 1

    payloads = _trace_payloads(capsys.readouterr().out)
    begin = next(payload for payload in payloads if payload["stage"] == "llm_manager.remote_generate_begin")
    done = next(payload for payload in payloads if payload["stage"] == "llm_manager.remote_generate_done")
    assert begin["request_id"] == "sticky-request"
    assert begin["request_instance_id"] == remote_call["request_id"]
    assert begin["server_id"] == "server-0"
    assert done["request_instance_id"] == remote_call["request_id"]
    assert done["output_tokens"] == 2
