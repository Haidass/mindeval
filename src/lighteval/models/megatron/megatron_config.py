# MIT License

# Copyright (c) 2024 The HuggingFace Team

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from lighteval.models.abstract_model import ModelConfig


DEFAULT_PROVIDER = "lighteval.models.megatron.model_provider:model_provider"


class MegatronCheckpointConfig(BaseModel, extra="forbid"):
    model_provider: str = DEFAULT_PROVIDER
    megatron_argv: list[str] = Field(default_factory=list)

    @classmethod
    def from_path(cls, path: str) -> "MegatronCheckpointConfig":
        with open(path) as handle:
            return cls(**yaml.safe_load(handle)["model_parameters"])


class MegatronEvaluationParameters(BaseModel, extra="forbid"):
    batch_size: PositiveInt | None = None
    max_length: PositiveInt = 4096
    max_gen_toks: PositiveInt = 256
    add_special_tokens: bool = False
    skip_special_tokens: bool = True
    pairwise_tokenization: bool = False
    move_trailing_context_space: bool = True
    override_chat_template: bool | None = None
    use_kv_cache: bool = True


class MegatronModelConfig(ModelConfig):
    model_config = ConfigDict(extra="ignore")

    model_name: str
    checkpoint_path: str
    checkpoint_id: str
    tokenizer_path: str
    model_provider: str = DEFAULT_PROVIDER
    megatron_argv: list[str] = Field(default_factory=list)
    batch_size: PositiveInt | None = None
    max_length: PositiveInt = 4096
    max_gen_toks: PositiveInt = 256
    add_special_tokens: bool = False
    skip_special_tokens: bool = True
    pairwise_tokenization: bool = False
    move_trailing_context_space: bool = True
    multichoice_continuations_start_space: bool | None = None
    override_chat_template: bool | None = None
    use_kv_cache: bool = True


class MegatronLoggingConfig(BaseModel, extra="forbid"):
    output_dir: str
    results_path_template: str | None = None
    save_details: bool = True
    push_to_hub: bool = False
    push_to_tensorboard: bool = False
    public_run: bool = False
    results_org: str | None = None
    use_wandb: bool = False
    tensorboard_metric_prefix: str = "eval"


class MegatronTasksConfig(BaseModel, extra="forbid"):
    tasks: str
    custom_tasks: str | None = None
    max_samples: int | None = None
    dataset_loading_processes: PositiveInt = 1
    num_fewshot_seeds: PositiveInt = 1
    load_tasks_multilingual: bool = False


class MegatronRunConfig(BaseModel, extra="forbid"):
    model_parameters: MegatronEvaluationParameters
    logging: MegatronLoggingConfig
    tasks: MegatronTasksConfig
    remove_reasoning_tags: bool = True
    reasoning_tags: str | list[tuple[str, str]] = '[("<think>", "</think>")]'

    @classmethod
    def from_path(cls, path: str) -> "MegatronRunConfig":
        with open(path) as handle:
            return cls(**yaml.safe_load(handle))
