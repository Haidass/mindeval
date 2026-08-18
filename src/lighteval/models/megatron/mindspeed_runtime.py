# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import importlib
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lighteval.models.megatron.megatron_config import MegatronModelConfig
from lighteval.utils.parallelism import clear_device_cache


@contextmanager
def _argv_scope(argv: list[str]) -> Iterator[None]:
    original = sys.argv
    sys.argv = ["lighteval-megatron", *argv]
    try:
        yield
    finally:
        sys.argv = original


def _runtime_argv(config: MegatronModelConfig) -> list[str]:
    argv = [
        "--load",
        config.checkpoint_path,
        "--tokenizer-type",
        "PretrainedFromHF",
        "--tokenizer-name-or-path",
        config.tokenizer_path,
        *config.megatron_argv,
    ]
    if config.use_kv_cache:
        argv.append("--use-kv-cache")
    return argv


def _load_provider(path: str) -> Callable[..., Any]:
    module_name, function_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


@dataclass(frozen=True)
class MindSpeedBindings:
    initialize_megatron: Callable[..., Any]
    get_args: Callable[..., Any]
    get_tokenizer: Callable[..., Any]
    from_pretrained: Callable[..., Any]
    get_ltor_masks_and_position_ids: Callable[..., Any]
    device: Callable[[], torch.device]


def _load_bindings() -> MindSpeedBindings:
    mindspeed_llm = importlib.import_module("mindspeed_llm")
    getattr(mindspeed_llm, "megatron_adaptor")

    from mindspeed_llm.tasks.inference.module import MegatronModuleForCausalLM

    from megatron.training import get_args, get_tokenizer
    from megatron.training.initialize import initialize_megatron
    from megatron.training.utils import get_ltor_masks_and_position_ids

    return MindSpeedBindings(
        initialize_megatron=initialize_megatron,
        get_args=get_args,
        get_tokenizer=get_tokenizer,
        from_pretrained=MegatronModuleForCausalLM.from_pretrained,
        get_ltor_masks_and_position_ids=get_ltor_masks_and_position_ids,
        device=lambda: torch.device("npu", torch.npu.current_device()),
    )


class MindSpeedRuntime:
    def __init__(self, *, model: Any, tokenizer: Any, args: Any, bindings: MindSpeedBindings):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.bindings = bindings
        self.device = bindings.device()

    @classmethod
    def load(
        cls,
        config: MegatronModelConfig,
        bindings_loader: Callable[[], MindSpeedBindings] = _load_bindings,
    ) -> "MindSpeedRuntime":
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise NotImplementedError("The LightEval Megatron backend currently requires WORLD_SIZE=1")

        tracker = Path(config.checkpoint_path) / "latest_checkpointed_iteration.txt"
        loaded_iteration = tracker.read_text().strip()
        expected_iteration = str(int(config.checkpoint_id.removeprefix("iter_")))
        if loaded_iteration != expected_iteration:
            raise ValueError(
                f"checkpoint_id {config.checkpoint_id} does not match tracker iteration {loaded_iteration}"
            )

        with _argv_scope(_runtime_argv(config)):
            bindings = bindings_loader()
            bindings.initialize_megatron(args_defaults={"no_load_rng": True, "no_load_optim": True})

        args = bindings.get_args()
        parallel_sizes = (
            args.world_size,
            args.tensor_model_parallel_size,
            args.pipeline_model_parallel_size,
            args.data_parallel_size,
            args.context_parallel_size,
            args.expert_model_parallel_size,
        )
        if any(size != 1 for size in parallel_sizes):
            raise NotImplementedError(
                "The LightEval Megatron backend currently requires world_size=1 and TP/PP/DP/CP/EP=1"
            )
        if not args.use_mcore_models:
            raise NotImplementedError("The LightEval Megatron backend currently requires MCore")

        provider = _load_provider(config.model_provider)
        model = bindings.from_pretrained(
            model_provider=provider,
            pretrained_model_name_or_path=config.checkpoint_path,
        )
        model.eval()
        tokenizer = bindings.get_tokenizer().tokenizer
        return cls(model=model, tokenizer=tokenizer, args=args, bindings=bindings)

    @torch.inference_mode()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        attention_mask, _, position_ids = self.bindings.get_ltor_masks_and_position_ids(
            data=input_ids,
            eod_token=None,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        )
        logits = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        return logits[..., : len(self.tokenizer)]

    @torch.inference_mode()
    def generate_tokens(self, token_ids: list[list[int]], *, max_new_tokens: int) -> list[list[int]]:
        output = self.model.generate(
            input_ids=[list(row) for row in token_ids],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            top_k=0,
            top_p=1.0,
            detokenize=False,
            include_input=False,
            stream=False,
            return_output_log_probs=False,
        )
        if torch.is_tensor(output):
            output = output.unsqueeze(0) if output.ndim == 1 else output
            return [row.tolist() for row in output]
        return [row.tolist() if torch.is_tensor(row) else list(row) for row in output]

    def cleanup(self) -> None:
        if self.model is not None:
            self.args.model = None
            self.model = None
            clear_device_cache()
