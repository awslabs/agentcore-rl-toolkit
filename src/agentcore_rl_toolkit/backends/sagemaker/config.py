from dataclasses import dataclass, field
from typing import Literal, TypeVar

import yaml

from agentcore_rl_toolkit.backends.metrics import MetricsBackend


@dataclass
class Config:
    # --- SageMaker / model ---
    region: str = "us-east-1"
    base_model_arn: str = ""
    role_arn: str = ""
    s3_output_path: str = ""
    model_package_group_arn: str = ""
    lora_rank: int = 32
    lora_alpha: int = 64
    resume_from_model_package: str = ""

    # --- ACR / rollout ---
    # An AgentCoreRuntimeApp agent: reads model config from ``_config`` and returns ``{"reward": float}``.
    agent_runtime_arn: str = ""
    max_rollout_time: float = 1800.0
    acr_tps_limit: int = 5
    gateway_port: int = 0
    # "tree": re-tokenization drift forks a rollout into multiple records.
    # "linear": heal the drift with served token ids; one record per branch of the session tree
    # (an append-only rollout is one record).
    history_mode: Literal["tree", "linear"] = "linear"
    # Passed to the gateway renderer's apply_chat_template, e.g. {"enable_thinking": false}.
    chat_template_kwargs: dict = field(default_factory=dict)

    # --- RL training ---
    batch_size: int = 32
    responses_per_prompt: int = 4
    learning_rate: float = 1e-5
    max_context_tokens: int = 32768
    max_new_tokens: int = 2048
    temperature: float = 1.0
    epochs: int = 1
    save_every: int = -1
    loss: Literal["ppo", "importance_sampling", "cispo"] = "ppo"
    save_weights_at_end: bool = False
    # Seconds to wait on each forward_backward / optim_step / save call.
    train_op_timeout: float = 600.0
    # Stop the run (after a save_state checkpoint) once the session's BillableTokenUsage, priced at
    # the model's public list price, reaches this many dollars. None disables the check.
    max_budget_usd: float | None = None

    # --- Dataset ---
    dataset_path: str = ""
    max_prompts: int = 0

    # --- Evaluation ---
    eval_dataset_path: str = ""
    eval_every: int = 0
    eval_max_prompts: int = 200
    eval_temperature: float = 0.0

    # --- Logging ---
    wandb_project: str = ""
    wandb_run_name: str = ""
    rollout_log_path: str = ""  # JSONL file for per-rollout diagnostics; auto-named if empty
    metrics_backend: MetricsBackend | None = None


ConfigT = TypeVar("ConfigT", bound=Config)


def load_config(path: str, config_cls: type[ConfigT] = Config) -> ConfigT:
    """Load a YAML file into ``config_cls``: ``Config``, or a recipe's subclass that adds fields.

    Keys that ``config_cls`` does not define are ignored, so one YAML file can serve several
    recipes (e.g. ``train_grpo`` skips the fields only ``train_dapo`` reads). Returns an
    instance of ``config_cls``.
    """
    with open(path) as f:
        raw: dict = yaml.safe_load(f) or {}

    fields = config_cls.__dataclass_fields__
    return config_cls(**{k: v for k, v in raw.items() if k in fields})
