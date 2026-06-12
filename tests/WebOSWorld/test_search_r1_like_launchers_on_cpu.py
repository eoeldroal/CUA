from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASE_LAUNCHER = ROOT / "WebOSWorld" / "search_r1_like" / "run_qwen2.5-3b_instruct_search_multiturn.sh"
ASYNC_SKD_LAUNCHER = ROOT / "WebOSWorld" / "search_r1_like" / "run_qwen3_search_async_skd.sh"
ON_POLICY_KD_LAUNCHER = ROOT / "WebOSWorld" / "search_r1_like" / "run_qwen3_search_on_policy_kd.sh"


def _write_executable(path: Path, content: str) -> None:
    path.write_text(textwrap.dedent(content), encoding="utf-8")
    path.chmod(0o755)


def _make_fake_python(tmp_path: Path) -> tuple[Path, Path]:
    trace_file = tmp_path / "python_trace.jsonl"
    stub = tmp_path / "python_stub.py"
    _write_executable(
        stub,
        f"""\
        #!/usr/bin/env python3
        import json
        import os
        import sys
        from pathlib import Path

        trace_path = Path({str(trace_file)!r})
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {{
            "argv": sys.argv[1:],
            "cwd": os.getcwd(),
            "stdin": sys.stdin.read() if len(sys.argv) > 1 and sys.argv[1] == "-" else None,
            "env": {{
                "PYTHONPATH": os.environ.get("PYTHONPATH"),
                "SCORING_MODE": os.environ.get("SCORING_MODE"),
                "SEARCH_R1_ENV_FILE": os.environ.get("SEARCH_R1_ENV_FILE"),
                "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY"),
                "VERL_ASYNC_SKD_EVENT_LOG": os.environ.get("VERL_ASYNC_SKD_EVENT_LOG"),
            }},
        }}
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\\n")
        sys.exit(0)
        """,
    )
    return stub, trace_file


def _read_trace(trace_file: Path) -> list[dict]:
    if not trace_file.exists():
        return []
    return [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def _launcher_env(tmp_path: Path, fake_python: Path, env_file: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "ENV_FILE": str(env_file),
        "TRAIN_DATA": str(tmp_path / "train.parquet"),
        "VAL_DATA": str(tmp_path / "test.parquet"),
        "TOOL_CONFIG": str(ROOT / "WebOSWorld" / "config" / "tool_config" / "search_r1_tool_config.yaml"),
        "DEFAULT_LOCAL_DIR": str(tmp_path / "ckpt"),
        "VALIDATION_DATA_DIR": str(tmp_path / "val"),
        "PROJECT_NAME": "search_r1_test_project",
        "EXPERIMENT_NAME": "search_r1_test_experiment",
    }


def test_base_search_launcher_wires_reward_and_tool_agent(tmp_path: Path):
    fake_python, trace_file = _make_fake_python(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("SCORING_MODE=em\n", encoding="utf-8")

    result = subprocess.run(
        ["bash", str(BASE_LAUNCHER)],
        cwd=str(ROOT),
        env=_launcher_env(tmp_path, fake_python, env_file),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    trace = _read_trace(trace_file)
    assert len(trace) == 1
    entry = trace[0]
    argv = entry["argv"]
    assert argv[:2] == ["-m", "verl.trainer.main_ppo"]
    assert f"--config-path={ROOT / 'WebOSWorld' / 'search_r1_like' / 'config'}" in argv
    assert "--config-name=search_multiturn_grpo" in argv
    assert f"reward.custom_reward_function.path={ROOT / 'WebOSWorld' / 'search_r1_like' / 'reward_fn_search_r1.py'}" in argv
    assert "reward.custom_reward_function.name=compute_score" in argv
    assert "+reward.custom_reward_function.reward_kwargs.scoring_mode=em" in argv
    assert f"+reward.custom_reward_function.reward_kwargs.dotenv_path={env_file}" in argv
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent" in argv
    assert f"actor_rollout_ref.rollout.multi_turn.tool_config_path={ROOT / 'WebOSWorld' / 'config' / 'tool_config' / 'search_r1_tool_config.yaml'}" in argv
    assert entry["cwd"] == str(ROOT)
    assert entry["env"]["SEARCH_R1_ENV_FILE"] == str(env_file)
    assert entry["env"]["SCORING_MODE"] == "em"
    assert entry["env"]["PYTHONPATH"].startswith(f"{ROOT}:")


def test_base_search_launcher_rejects_invalid_scoring_mode_before_python(tmp_path: Path):
    fake_python, trace_file = _make_fake_python(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("SCORING_MODE=bad_mode\n", encoding="utf-8")

    result = subprocess.run(
        ["bash", str(BASE_LAUNCHER)],
        cwd=str(ROOT),
        env=_launcher_env(tmp_path, fake_python, env_file),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Invalid SCORING_MODE=bad_mode" in result.stderr
    assert _read_trace(trace_file) == []


def test_base_search_launcher_requires_openai_key_for_llm_judge(tmp_path: Path):
    fake_python, trace_file = _make_fake_python(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("SCORING_MODE=llm_judge\n", encoding="utf-8")
    env = _launcher_env(tmp_path, fake_python, env_file)
    env["OPENAI_API_KEY"] = ""

    result = subprocess.run(
        ["bash", str(BASE_LAUNCHER)],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "OPENAI_API_KEY" in result.stderr
    assert _read_trace(trace_file) == []


def test_async_skd_launcher_configures_teacher_student_and_skd_loop(tmp_path: Path):
    fake_python, trace_file = _make_fake_python(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("SCORING_MODE=llm_judge\nOPENAI_API_KEY=sk-test\n", encoding="utf-8")
    env = _launcher_env(tmp_path, fake_python, env_file)
    env.update(
        {
            "STUDENT_MODEL_PATH": str(tmp_path / "student"),
            "TEACHER_MODEL_PATH": str(tmp_path / "teacher"),
            "SKD_LOG_DIR": str(tmp_path / "skd_logs"),
        }
    )

    result = subprocess.run(
        ["bash", str(ASYNC_SKD_LAUNCHER)],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    trace = _read_trace(trace_file)
    assert len(trace) == 1
    argv = trace[0]["argv"]
    assert argv[:2] == ["-m", "verl.trainer.main_ppo"]
    assert f"actor_rollout_ref.model.path={tmp_path / 'student'}" in argv
    assert f"distillation.teacher_models.teacher_model.model_path={tmp_path / 'teacher'}" in argv
    assert "distillation.enabled=True" in argv
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=skd_agent" in argv
    assert (
        "+actor_rollout_ref.rollout.agent.agent_loop_manager_class="
        "verl.experimental.async_skd.manager.AsyncSkdAgentLoopManager"
    ) in argv
    assert "+actor_rollout_ref.rollout.agent.async_skd_mode=lookahead" in argv
    assert "actor_rollout_ref.rollout.multi_turn.format=qwen3_coder" in argv
    assert "+reward.custom_reward_function.reward_kwargs.scoring_mode=llm_judge" in argv
    assert trace[0]["env"]["OPENAI_API_KEY"] == "sk-test"
    assert trace[0]["env"]["SEARCH_R1_ENV_FILE"] == str(env_file)
    assert trace[0]["env"]["VERL_ASYNC_SKD_EVENT_LOG"].endswith("async_skd_events.jsonl")


def test_on_policy_kd_launcher_keeps_tool_agent_and_distillation(tmp_path: Path):
    fake_python, trace_file = _make_fake_python(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("SCORING_MODE=em\n", encoding="utf-8")
    env = _launcher_env(tmp_path, fake_python, env_file)
    env.update(
        {
            "STUDENT_MODEL_PATH": str(tmp_path / "student"),
            "TEACHER_MODEL_PATH": str(tmp_path / "teacher"),
        }
    )

    result = subprocess.run(
        ["bash", str(ON_POLICY_KD_LAUNCHER)],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    trace = _read_trace(trace_file)
    assert len(trace) == 1
    argv = trace[0]["argv"]
    assert argv[:2] == ["-m", "verl.trainer.main_ppo"]
    assert "distillation.enabled=True" in argv
    assert f"actor_rollout_ref.model.path={tmp_path / 'student'}" in argv
    assert f"distillation.teacher_models.teacher_model.model_path={tmp_path / 'teacher'}" in argv
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent" in argv
    assert (
        "+actor_rollout_ref.rollout.agent.agent_loop_manager_class="
        "verl.experimental.async_skd.manager.AsyncSkdAgentLoopManager"
    ) not in argv
    assert "actor_rollout_ref.rollout.multi_turn.format=qwen3_coder" in argv
    assert "+reward.custom_reward_function.reward_kwargs.scoring_mode=em" in argv
