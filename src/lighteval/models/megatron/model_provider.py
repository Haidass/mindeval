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


def model_provider(pre_process: bool = True, post_process: bool = True):
    from mindspeed_llm.tasks.inference.module import GPTModelInfer

    from megatron.core.transformer.spec_utils import import_module
    from megatron.training import get_args
    from megatron.training.arguments import core_transformer_config_from_args

    args = get_args()
    if not args.use_mcore_models:
        raise ValueError("Megatron inference requires MCore models.")
    if args.sequence_parallel and args.use_kv_cache:
        raise ValueError("sequence_parallel cannot be combined with KV cache.")
    if args.num_layers_per_virtual_pipeline_stage is not None:
        raise ValueError("Inference does not support virtual pipeline parallelism.")
    if args.spec is not None and (not isinstance(args.spec, (list, tuple)) or len(args.spec) != 2):
        raise ValueError("When provided, --spec must contain two values: module and symbol.")

    config = core_transformer_config_from_args(args)
    if args.spec is None:
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_local_spec,
            get_gpt_layer_with_transformer_engine_spec,
        )

        get_default_layer_spec = (
            get_gpt_layer_with_transformer_engine_spec
            if args.transformer_impl == "transformer_engine"
            else get_gpt_layer_local_spec
        )
        transformer_layer_spec = get_default_layer_spec(args.num_experts, args.moe_grouped_gemm)
    else:
        transformer_layer_spec = import_module(args.spec)
        if transformer_layer_spec is None:
            raise ImportError(f"Could not import transformer layer spec {args.spec!r}.")

    return GPTModelInfer(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=args.sequence_parallel,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        seq_len_interpolation_factor=args.rotary_seq_len_interpolation_factor,
    )
