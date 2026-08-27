# MIT License

# Copyright (c) 2024 The HuggingFace Team

import yaml

from lighteval.models.megatron.megatron_config import MegatronCheckpointConfig, MegatronRunConfig


def test_checkpoint_config_reads_only_model_structure_from_root_yaml(tmp_path, model_payload):
    payload = {
        "training": {"train_iters": 190734},
        "model_parameters": {
            "model_provider": model_payload["model_provider"],
            "megatron_argv": model_payload["megatron_argv"],
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload))

    config = MegatronCheckpointConfig.from_path(str(path))

    assert config.model_provider == model_payload["model_provider"]
    assert config.megatron_argv[-2:] == ["--micro-batch-size", "1"]


def test_run_config_reads_existing_eval_yaml(tmp_path):
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model_parameters": {
                    "batch_size": 4,
                    "max_length": 2048,
                    "max_gen_toks": 32,
                    "use_kv_cache": False,
                },
                "logging": {"output_dir": str(tmp_path / "results")},
                "tasks": {"tasks": "piqa_local|0"},
                "remove_reasoning_tags": True,
                "reasoning_tags": "[('<think>', '</think>')]",
            }
        )
    )

    config = MegatronRunConfig.from_path(str(path))

    assert config.logging.output_dir == str(tmp_path / "results")
    assert config.logging.save_details is True
    assert config.tasks.tasks == "piqa_local|0"
    assert config.tasks.dataset_loading_processes == 1
    assert config.model_parameters.batch_size == 4
    assert config.model_parameters.max_length == 2048
    assert config.model_parameters.max_gen_toks == 32
    assert config.model_parameters.use_kv_cache is False
