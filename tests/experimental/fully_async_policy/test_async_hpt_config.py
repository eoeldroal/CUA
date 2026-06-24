import pytest
from omegaconf import OmegaConf

from verl.experimental.fully_async_policy import fully_async_main
from verl.experimental.fully_async_policy.hpt_config import validate_async_hpt_config
from verl.trainer import main_ppo


def _hpt_config(**overrides):
    config = OmegaConf.create(
        {
            "async_hpt": {
                "enabled": True,
                "tau_dataset_path": "/tmp/tau.parquet",
            },
            "algorithm": {
                "adv_estimator": "grpo",
                "norm_adv_by_std_in_grpo": False,
                "rollout_correction": {
                    "bypass_mode": False,
                    "rollout_is": None,
                    "rollout_rs": None,
                },
            },
            "actor_rollout_ref": {
                "actor": {
                    "policy_loss": {
                        "loss_mode": "vanilla",
                    },
                },
                "rollout": {
                    "mode": "async",
                    "n": 6,
                    "calculate_log_probs": True,
                },
            },
            "async_training": {
                "partial_rollout": False,
            },
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, merge=True)
    return config


def _fully_async_main_config(**overrides):
    config = _hpt_config()
    OmegaConf.update(config, "async_training.use_trainer_do_validate", False, merge=True)
    OmegaConf.update(config, "trainer.device", "cpu", merge=True)
    OmegaConf.update(config, "rollout.nnodes", 1, merge=True)
    OmegaConf.update(config, "rollout.n_gpus_per_node", 2, merge=True)
    OmegaConf.update(config, "actor_rollout_ref.rollout.nnodes", 99, merge=True)
    OmegaConf.update(config, "actor_rollout_ref.rollout.n_gpus_per_node", 99, merge=True)
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, merge=True)
    return config


def test_validate_async_hpt_config_accepts_v1_contract():
    hpt_config = validate_async_hpt_config(_hpt_config())

    assert hpt_config.enabled is True
    assert hpt_config.tau_dataset_path == "/tmp/tau.parquet"
    assert hpt_config.loss_aggregation == "prompt_equal"
    assert hpt_config.rl_old_logprob_source == "rollout"
    assert hpt_config.tau_messages_key == "tau_messages"
    assert hpt_config.fail_on_missing_tau is False
    assert hpt_config.trajectory_scheduler.enabled is False


def test_validate_async_hpt_config_accepts_trajectory_scheduler_gate():
    hpt_config = validate_async_hpt_config(_hpt_config(**{"async_hpt.trajectory_scheduler.enabled": True}))

    assert hpt_config.trajectory_scheduler.enabled is True


def test_validate_async_hpt_config_rejects_trajectory_scheduler_without_hpt():
    config = _hpt_config(
        **{
            "async_hpt.enabled": False,
            "async_hpt.trajectory_scheduler.enabled": True,
            "async_hpt.tau_dataset_path": None,
        }
    )

    with pytest.raises(ValueError, match="trajectory_scheduler.*requires async_hpt.enabled=true"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_trajectory_scheduler_without_async_rollout():
    config = _hpt_config(
        **{
            "async_hpt.trajectory_scheduler.enabled": True,
            "actor_rollout_ref.rollout.mode": "sync",
        }
    )

    with pytest.raises(ValueError, match="trajectory_scheduler.*rollout.mode=async"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_trajectory_scheduler_with_partial_rollout():
    config = _hpt_config(
        **{
            "async_hpt.trajectory_scheduler.enabled": True,
            "async_training.partial_rollout": True,
        }
    )

    with pytest.raises(ValueError, match="trajectory_scheduler.*partial_rollout=False"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_disabled_is_noop_for_hpt_specific_contracts():
    config = _hpt_config(
        **{
            "async_hpt.enabled": False,
            "async_hpt.tau_dataset_path": None,
            "algorithm.adv_estimator": "gae",
            "algorithm.rollout_correction.bypass_mode": True,
            "actor_rollout_ref.rollout.calculate_log_probs": False,
        }
    )

    hpt_config = validate_async_hpt_config(config)

    assert hpt_config.enabled is False
    assert hpt_config.tau_dataset_path is None


def test_validate_async_hpt_config_rejects_grpo_as_policy_loss_mode():
    config = _hpt_config(**{"actor_rollout_ref.actor.policy_loss.loss_mode": "grpo"})

    with pytest.raises(ValueError, match="policy_loss.loss_mode.*algorithm.adv_estimator"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_unsupported_base_policy_loss_mode():
    config = _hpt_config(**{"actor_rollout_ref.actor.policy_loss.loss_mode": "cispo"})

    with pytest.raises(ValueError, match="supports.*policy_loss.loss_mode.*vanilla"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_non_grpo_advantage_estimator():
    config = _hpt_config(**{"algorithm.adv_estimator": "gae"})

    with pytest.raises(ValueError, match="algorithm.adv_estimator.*grpo"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_grpo_std_normalization():
    config = _hpt_config(**{"algorithm.norm_adv_by_std_in_grpo": True})

    with pytest.raises(ValueError, match="norm_adv_by_std_in_grpo=False"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_missing_rollout_log_probs():
    config = _hpt_config(**{"actor_rollout_ref.rollout.calculate_log_probs": False})

    with pytest.raises(ValueError, match="calculate_log_probs=True"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_bypass_mode():
    config = _hpt_config(**{"algorithm.rollout_correction.bypass_mode": True})

    with pytest.raises(ValueError, match="rollout_correction.*neutral"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_rollout_correction_helpers():
    config = _hpt_config(**{"algorithm.rollout_correction.rollout_is": "truncate"})

    with pytest.raises(ValueError, match="rollout_correction.*neutral"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_missing_tau_dataset_path():
    config = _hpt_config(**{"async_hpt.tau_dataset_path": None})

    with pytest.raises(ValueError, match="tau_dataset_path"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_non_prompt_equal_aggregation():
    config = _hpt_config(**{"async_hpt.loss_aggregation": "token-mean"})

    with pytest.raises(ValueError, match="loss_aggregation"):
        validate_async_hpt_config(config)


def test_validate_async_hpt_config_rejects_non_rollout_old_logprob_source():
    config = _hpt_config(**{"async_hpt.rl_old_logprob_source": "actor"})

    with pytest.raises(ValueError, match="rl_old_logprob_source"):
        validate_async_hpt_config(config)


def test_fully_async_main_rejects_invalid_hpt_config_before_expensive_run(monkeypatch):
    config = _fully_async_main_config(**{"actor_rollout_ref.rollout.calculate_log_probs": False})
    calls = {"auto_set_device": 0, "run_ppo": 0}

    def fail_if_device_setup_runs(config):
        del config
        calls["auto_set_device"] += 1
        raise AssertionError("auto_set_device should not run after invalid HPT config")

    def fail_if_run_ppo_runs(*args, **kwargs):
        del args, kwargs
        calls["run_ppo"] += 1
        raise AssertionError("run_ppo should not run after invalid HPT config")

    monkeypatch.setattr(fully_async_main, "auto_set_device", fail_if_device_setup_runs)
    monkeypatch.setattr(main_ppo, "run_ppo", fail_if_run_ppo_runs)

    with pytest.raises(ValueError, match="calculate_log_probs=True"):
        fully_async_main.main.__wrapped__(config)

    assert calls == {"auto_set_device": 0, "run_ppo": 0}


def test_fully_async_main_passes_valid_hpt_config_to_run_ppo(monkeypatch):
    config = _fully_async_main_config()
    calls = {}

    def fake_auto_set_device(config):
        calls["device"] = config.trainer.device

    def fake_run_ppo(config, *, task_runner_class):
        calls["task_runner_class"] = task_runner_class
        calls["rollout_nnodes"] = config.actor_rollout_ref.rollout.nnodes
        calls["rollout_n_gpus_per_node"] = config.actor_rollout_ref.rollout.n_gpus_per_node

    monkeypatch.setattr(fully_async_main, "auto_set_device", fake_auto_set_device)
    monkeypatch.setattr(main_ppo, "run_ppo", fake_run_ppo)

    fully_async_main.main.__wrapped__(config)

    assert calls == {
        "device": "cpu",
        "task_runner_class": fully_async_main.FullyAsyncTaskRunner,
        "rollout_nnodes": 1,
        "rollout_n_gpus_per_node": 2,
    }
