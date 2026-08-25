# MIT License

# Copyright (c) 2024 The HuggingFace Team

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def model_payload(tmp_path):
    return {
        "model_name": "qwen-test",
        "checkpoint_path": str(tmp_path / "root"),
        "checkpoint_id": "iter_0000042",
        "tokenizer_path": str(tmp_path / "root" / "tokenizer"),
        "model_provider": "operator:add",
        "megatron_argv": [
            "--use-mcore-models",
            "--tensor-model-parallel-size",
            "2",
            "--pipeline-model-parallel-size",
            "2",
            "--micro-batch-size",
            "1",
        ],
        "cache_dir": str(tmp_path / "cache"),
        "batch_size": None,
        "max_length": 4096,
        "max_gen_toks": 256,
        "add_special_tokens": False,
        "skip_special_tokens": True,
        "pairwise_tokenization": False,
        "move_trailing_context_space": True,
        "override_chat_template": None,
        "use_kv_cache": True,
    }


@pytest.fixture
def fake_bindings():
    from lighteval.models.megatron.mindspeed_runtime import MindSpeedBindings

    args = SimpleNamespace(world_size=4, data_parallel_size=1, use_mcore_models=True)
    model = Mock()
    model.eval = Mock()
    tokenizer = object()
    bindings = MindSpeedBindings(
        initialize_megatron=Mock(),
        get_args=Mock(return_value=args),
        get_tokenizer=Mock(return_value=SimpleNamespace(tokenizer=tokenizer)),
        from_pretrained=Mock(return_value=model),
        get_ltor_masks_and_position_ids=Mock(),
        device=Mock(return_value="npu:0"),
    )
    return bindings, model, tokenizer
