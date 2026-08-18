# lighteval_mindspeed

这个仓库在 LightEval 的基础上接入了 MindSpeed/Megatron，用来直接评测昇腾 NPU 上的原生 Megatron checkpoint，不需要先转换成 Hugging Face 或 safetensors。

目前先支持单 NPU：`WORLD_SIZE=1`，TP/PP/DP/CP/EP 都是 1，只支持 MCore 模型。

## 昇腾 NPU / MindSpeed Megatron 支持

### 环境

运行前需要准备彼此匹配的：

- CANN
- PyTorch 和 torch-npu
- MindSpeed Core
- MindSpeed-LLM 2.3.x，以及它使用的 Megatron Core 0.12.x

仓库里的 `megatron` extra 只固定 `numpy==1.26.0`，不会安装上述 NPU 运行栈。

```bash
git clone https://github.com/cerottas/lighteval_mindspeed.git
cd lighteval_mindspeed
pip install -e ".[megatron]"
```

### 模型配置

模型配置单独写成一个 YAML，例如 `model.yaml`：

```yaml
model_parameters:
  model_name: qwen3-143m
  checkpoint_path: /path/to/checkpoint-root
  checkpoint_id: iter_0190734
  tokenizer_path: /path/to/tokenizer
  cache_dir: /path/to/writable/cache
  batch_size: 4
  max_length: 4096
  max_gen_toks: 32
  add_special_tokens: false
  skip_special_tokens: true
  pairwise_tokenization: false
  move_trailing_context_space: true
  override_chat_template: false
  use_kv_cache: true
  megatron_argv:
    - --use-mcore-models
    - --tensor-model-parallel-size
    - "1"
    - --pipeline-model-parallel-size
    - "1"
    - --expert-model-parallel-size
    - "1"
    - --spec
    - mindspeed_llm.tasks.models.spec.qwen3_spec
    - layer_spec
    - --kv-channels
    - "64"
    - --qk-layernorm
    - --num-layers
    - "30"
    - --hidden-size
    - "576"
    - --use-rotary-position-embeddings
    - --num-attention-heads
    - "9"
    - --ffn-hidden-size
    - "1536"
    - --max-position-embeddings
    - "4096"
    - --seq-length
    - "4096"
    - --make-vocab-size-divisible-by
    - "1"
    - --padded-vocab-size
    - "64000"
    - --rotary-base
    - "1000000"
    - --micro-batch-size
    - "1"
    - --disable-bias-linear
    - --swiglu
    - --normalization
    - RMSNorm
    - --position-embedding-type
    - rope
    - --norm-epsilon
    - "1e-6"
    - --hidden-dropout
    - "0"
    - --attention-dropout
    - "0"
    - --no-gradient-accumulation-fusion
    - --attention-softmax-in-fp32
    - --exit-on-missing-checkpoint
    - --no-masked-softmax-fusion
    - --group-query-attention
    - --num-query-groups
    - "3"
    - --seed
    - "42"
    - --bf16
```

几个路径的含义：

- `checkpoint_path` 指向 checkpoint 根目录，根目录中应有 `latest_checkpointed_iteration.txt`。
- `checkpoint_id` 是要加载的迭代目录，例如 `iter_0190734`。它需要和 tracker 中的 `190734` 对应。
- `tokenizer_path` 指向 Hugging Face tokenizer 目录。
- `cache_dir` 需要可写。

Qwen3 的模型实现不是放在 checkpoint 目录里，而是来自安装好的 MindSpeed-LLM。`--spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec` 用来定位对应的 layer spec。

Megatron checkpoint 通常不会自动在目录里生成一份可直接用于评测的 YAML。`megatron_argv` 需要和训练时的模型参数一致，可以参考训练归档配置、checkpoint 中保存的 args 和训练日志整理。

### 评测配置

评测配置再写一个 YAML，例如 `eval.yaml`：

```yaml
logging:
  output_dir: /path/to/writable/results
  save_details: true
  push_to_hub: false
  push_to_tensorboard: false
  public_run: false
  use_wandb: false
tasks:
  tasks: "lighteval|piqa|0"
  max_samples: null
  dataset_loading_processes: 1
  num_fewshot_seeds: 1
  load_tasks_multilingual: false
remove_reasoning_tags: true
reasoning_tags: '[("<think>", "</think>")]'
```

`logging.output_dir` 需要可写。要评测其他任务时，修改 `tasks.tasks` 即可。

### 运行

虽然只使用一张 NPU，Megatron 仍然会初始化单进程 distributed process group，所以使用 `torch.distributed.run` 启动：

```bash
python -m torch.distributed.run \
  --nproc_per_node=1 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=localhost \
  --master_port=29500 \
  -m lighteval megatron \
  --checkpoint-config-path /path/to/model.yaml \
  --lighteval-config-path /path/to/eval.yaml
```

模型初始化和 checkpoint 加载使用 MindSpeed/Megatron 的 `initialize_megatron` 和 `MegatronModuleForCausalLM.from_pretrained` 入口。LightEval 继续负责任务、数据集、few-shot、metric、结果保存和 cache。

当前实现支持：

- `loglikelihood`
- `loglikelihood_rolling`
- `greedy_until`
- 生成请求的 raw logits

当前限制：

- 单 NPU
- `WORLD_SIZE=1`
- TP/PP/DP/CP/EP 都是 1
- 只支持 MCore
- `num_samples=1`

其他 LightEval 任务和自定义任务的写法仍然沿用上游 LightEval。
