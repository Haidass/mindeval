# MIT License

# Copyright (c) 2024 The HuggingFace Team

import sys
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest

from lighteval.models.megatron.megatron_config import MegatronModelConfig
from lighteval.models.megatron.mindspeed_runtime import MindSpeedRuntime, _load_provider, _runtime_argv


def _config(model_payload, tmp_path):
    loader = tmp_path / "loader"
    loader.mkdir()
    (loader / "latest_checkpointed_iteration.txt").write_text("42\n")
    return MegatronModelConfig(**{**model_payload, "checkpoint_path": str(loader)})


def test_runtime_argv_uses_loader_tokenizer_root_arguments_and_kv_cache(model_payload, tmp_path):
    config = _config(model_payload, tmp_path)

    assert _runtime_argv(config) == [
        "--load",
        str(tmp_path / "loader"),
        "--tokenizer-type",
        "PretrainedFromHF",
        "--tokenizer-name-or-path",
        model_payload["tokenizer_path"],
        *model_payload["megatron_argv"],
        "--use-kv-cache",
    ]


def test_load_checks_tracker_and_scopes_argv(model_payload, fake_bindings, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    config = _config(model_payload, tmp_path)
    bindings, model, tokenizer = fake_bindings
    observed = []

    def load_bindings():
        observed.append(list(sys.argv))
        return bindings

    original_argv = sys.argv
    runtime = MindSpeedRuntime.load(config, bindings_loader=load_bindings)

    assert observed == [["lighteval-megatron", *_runtime_argv(config)]]
    assert sys.argv is original_argv
    bindings.initialize_megatron.assert_called_once_with(args_defaults={"no_load_rng": True, "no_load_optim": True})
    bindings.from_pretrained.assert_called_once_with(
        model_provider=ANY,
        pretrained_model_name_or_path=config.checkpoint_path,
    )
    model.eval.assert_called_once_with()
    assert runtime.model is model
    assert runtime.tokenizer is tokenizer


def test_tracker_must_match_checkpoint_id_before_loading_runtime(model_payload, tmp_path):
    config = _config(model_payload, tmp_path)
    (tmp_path / "loader" / "latest_checkpointed_iteration.txt").write_text("7\n")
    loader = Mock(side_effect=AssertionError("must remain lazy"))

    with pytest.raises(ValueError, match="iter_0000042.*7"):
        MindSpeedRuntime.load(config, bindings_loader=loader)

    loader.assert_not_called()


def test_world_size_must_match_torchrun(model_payload, fake_bindings, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    config = _config(model_payload, tmp_path)
    bindings, _, _ = fake_bindings

    with pytest.raises(NotImplementedError, match="WORLD_SIZE"):
        MindSpeedRuntime.load(config, bindings_loader=lambda: bindings)


def test_positive_data_parallel_and_mcore_are_the_only_parallel_requirements(
    model_payload, fake_bindings, tmp_path, monkeypatch
):
    monkeypatch.setenv("WORLD_SIZE", "4")
    config = _config(model_payload, tmp_path)
    bindings, _, _ = fake_bindings
    bindings.get_args.return_value.tensor_model_parallel_size = 2
    bindings.get_args.return_value.pipeline_model_parallel_size = 2

    MindSpeedRuntime.load(config, bindings_loader=lambda: bindings)

    bindings.get_args.return_value.data_parallel_size = 0
    with pytest.raises(NotImplementedError, match="data_parallel_size"):
        MindSpeedRuntime.load(config, bindings_loader=lambda: bindings)

    bindings.get_args.return_value.data_parallel_size = 1
    bindings.get_args.return_value.use_mcore_models = False
    with pytest.raises(NotImplementedError, match="MCore"):
        MindSpeedRuntime.load(config, bindings_loader=lambda: bindings)


def test_load_provider_parses_module_function_string(monkeypatch):
    provider = Mock()
    import_module = Mock(return_value=SimpleNamespace(add=provider))
    monkeypatch.setattr("lighteval.models.megatron.mindspeed_runtime.importlib.import_module", import_module)

    assert _load_provider("operator:add") is provider
    import_module.assert_called_once_with("operator")
