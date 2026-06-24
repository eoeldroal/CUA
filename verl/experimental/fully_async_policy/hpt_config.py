from __future__ import annotations

from typing import Any, Literal

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


SUPPORTED_HPT_BASE_POLICY_LOSS_MODES = frozenset({"vanilla"})


class AsyncHptTrajectorySchedulerConfig(BaseModel):
    """HPT-only trajectory-attempt scheduler gate."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False


class AsyncHptConfig(BaseModel):
    """Validated in-process view of the async HPT config block."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    gamma: float = Field(default=0.0, ge=0.0, le=1.0)
    beta: float = Field(default=1.0, ge=0.0)
    alpha: float = Field(default=1.0, ge=0.0)
    loss_aggregation: Literal["prompt_equal"] = "prompt_equal"
    rl_old_logprob_source: Literal["rollout"] = "rollout"
    tau_dataset_path: str | None = None
    tau_messages_key: str = "tau_messages"
    success_score_key: str = "web_osgym_env_reward_score"
    success_threshold: float = 0.0
    k_max: int | None = Field(default=None, ge=0)
    fail_on_missing_tau: bool = False
    trajectory_scheduler: AsyncHptTrajectorySchedulerConfig = Field(
        default_factory=AsyncHptTrajectorySchedulerConfig
    )

    @field_validator("tau_dataset_path")
    @classmethod
    def _strip_empty_tau_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("success_score_key")
    @classmethod
    def _strip_success_score_key(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("success_score_key must not be empty")
        return value

    @field_validator("tau_messages_key")
    @classmethod
    def _strip_tau_messages_key(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("tau_messages_key must not be empty")
        return value


def validate_async_hpt_config(config: DictConfig) -> AsyncHptConfig:
    """Validate the v1 async HPT config contract and return normalized values.

    HPT is a wrapper around the base actor policy objective. This function
    validates only the no-op/v1 contract; later HPT steps will add gate,
    assembler, and loss-wrapper behavior behind this feature flag.
    """

    hpt_config = _load_async_hpt_config(config)
    if hpt_config.trajectory_scheduler.enabled and not hpt_config.enabled:
        raise ValueError("async_hpt.trajectory_scheduler.enabled requires async_hpt.enabled=true")
    if not hpt_config.enabled:
        return hpt_config

    if hpt_config.tau_dataset_path is None:
        raise ValueError("async_hpt.tau_dataset_path must be set when async_hpt.enabled=true")

    adv_estimator = OmegaConf.select(config, "algorithm.adv_estimator", default=None)
    if adv_estimator != "grpo":
        raise ValueError(
            "async_hpt.enabled=true currently requires algorithm.adv_estimator=grpo; "
            f"got {adv_estimator!r}"
        )

    norm_adv_by_std = OmegaConf.select(config, "algorithm.norm_adv_by_std_in_grpo", default=True)
    if norm_adv_by_std is not False:
        raise ValueError(
            "async_hpt.enabled=true currently requires algorithm.norm_adv_by_std_in_grpo=False "
            "for the Dr.GRPO-style v1 contract"
        )

    loss_mode = OmegaConf.select(config, "actor_rollout_ref.actor.policy_loss.loss_mode", default="vanilla")
    if loss_mode == "grpo":
        raise ValueError(
            "actor_rollout_ref.actor.policy_loss.loss_mode selects the base policy objective, not the "
            "advantage estimator. Use actor_rollout_ref.actor.policy_loss.loss_mode=vanilla and "
            "algorithm.adv_estimator=grpo for HPT v1."
        )
    if loss_mode not in SUPPORTED_HPT_BASE_POLICY_LOSS_MODES:
        supported = ", ".join(sorted(SUPPORTED_HPT_BASE_POLICY_LOSS_MODES))
        raise ValueError(
            "async_hpt.enabled=true currently supports "
            f"actor_rollout_ref.actor.policy_loss.loss_mode in {{{supported}}}; got {loss_mode!r}"
        )

    calculate_log_probs = OmegaConf.select(config, "actor_rollout_ref.rollout.calculate_log_probs", default=False)
    if calculate_log_probs is not True:
        raise ValueError(
            "async_hpt.enabled=true requires actor_rollout_ref.rollout.calculate_log_probs=True "
            "so RL rows can use rollout logprobs as the old policy anchor"
        )

    if hpt_config.trajectory_scheduler.enabled:
        rollout_mode = OmegaConf.select(config, "actor_rollout_ref.rollout.mode", default=None)
        if rollout_mode != "async":
            raise ValueError(
                "async_hpt.trajectory_scheduler.enabled requires "
                f"actor_rollout_ref.rollout.mode=async; got {rollout_mode!r}"
            )
        rollout_n = int(OmegaConf.select(config, "actor_rollout_ref.rollout.n", default=0))
        if rollout_n <= 1:
            raise ValueError(
                "async_hpt.trajectory_scheduler.enabled requires actor_rollout_ref.rollout.n > 1; "
                f"got {rollout_n}"
            )
        partial_rollout = OmegaConf.select(config, "async_training.partial_rollout", default=False)
        if partial_rollout is not False:
            raise ValueError(
                "async_hpt.trajectory_scheduler.enabled requires async_training.partial_rollout=False"
            )

    rollout_correction = OmegaConf.select(config, "algorithm.rollout_correction", default=None)
    if rollout_correction is not None:
        bypass_mode = OmegaConf.select(config, "algorithm.rollout_correction.bypass_mode", default=False)
        rollout_is = OmegaConf.select(config, "algorithm.rollout_correction.rollout_is", default=None)
        rollout_rs = OmegaConf.select(config, "algorithm.rollout_correction.rollout_rs", default=None)
        if bypass_mode is not False or rollout_is is not None or rollout_rs is not None:
            raise ValueError(
                "async_hpt.enabled=true requires algorithm.rollout_correction to stay neutral: "
                "bypass_mode=False, rollout_is=null, rollout_rs=null"
            )

    return hpt_config


def _load_async_hpt_config(config: DictConfig) -> AsyncHptConfig:
    raw_config = OmegaConf.select(config, "async_hpt", default={})
    if isinstance(raw_config, DictConfig):
        payload: Any = OmegaConf.to_container(raw_config, resolve=True)
    else:
        payload = raw_config
    if payload is None:
        payload = {}

    try:
        return AsyncHptConfig.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid async_hpt config: {exc}") from exc
