# lighteval_mindspeed

这是一个临时使用的 LightEval + MindSpeed/Megatron 版本，用来直接评测原生 Megatron checkpoint，不需要先转成 Hugging Face 或 safetensors。

## 安装

先准备相互匹配的 CANN、PyTorch、torch-npu、MindSpeed Core、MindSpeed-LLM 和 Megatron Core。本仓库不会安装这些运行环境，只补充 LightEval 侧依赖：

```bash
pip install -e ".[megatron]"
```

## Checkpoint 目录

一个模型根目录只保存一份配置和 tokenizer：

```text
checkpoint-root/
├── config.yaml
├── tokenizer/
├── iter_0001000/
├── iter_0002000/
└── iter_0003000/
```

`config.yaml` 只保存模型结构和 Megatron 加载参数：

```yaml
model_parameters:
  megatron_argv:
    - --use-mcore-models
    - --tensor-model-parallel-size
    - "1"
    - --pipeline-model-parallel-size
    - "1"
    # 其余内容使用训练时最终生效的模型参数
```

批量运行时会根据传入的根目录和扫描结果生成 `model_name`、`checkpoint_path`、`checkpoint_id`、`tokenizer_path` 和 cache 路径。模型结构由训练时保存的 `megatron_argv` 决定。

目前 Megatron 本身不会替我们生成这份评测配置。训练侧后续需要在启动训练前，把最终展开的参数写到根目录 `config.yaml`，并把 tokenizer 保存到根目录 `tokenizer/`；每个 `iter_*` 不重复保存。

## 评测配置

例如 `eval.yaml`：

```yaml
model_parameters:
  batch_size: null
  max_length: 4096
  max_gen_toks: 32
  add_special_tokens: false
  skip_special_tokens: true
  pairwise_tokenization: false
  move_trailing_context_space: true
  override_chat_template: false
  use_kv_cache: true
logging:
  output_dir: /path/to/eval-results
tasks:
  tasks: piqa_local|0
  custom_tasks: /path/to/local_piqa_task.py
```

## 运行

传根目录时默认评测全部 `iter_*`，按 iteration 从小到大串行执行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 lighteval megatron \
  --checkpoint-path /path/to/checkpoint-root \
  --lighteval-config-path /path/to/eval.yaml \
  --nproc-per-node 1
```

只评测一个包含首尾的范围：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 lighteval megatron \
  --checkpoint-path /path/to/checkpoint-root \
  --lighteval-config-path /path/to/eval.yaml \
  --nproc-per-node 1 \
  --range 1000-50000
```

也可以把 `--checkpoint-path` 直接指向一个 `iter_*`，此时只评测该 checkpoint。

设备数量不在代码中写死。当前真实验证范围是 `--nproc-per-node 1`、TP1/PP1；设备和进程数仍由运行命令指定。多进程以及 TP/PP/CP 等并行推理尚未验证，不能由当前单卡结果推断为已支持。

父进程只启动一次，在当前容器中为每个 checkpoint 依次启动一个新的 `torchrun`。它不会反复拉起或拉取镜像。执行中按 `Ctrl-C` 会同时中断当前 worker 和后续批次。

## 输出

结果写入评测 YAML 的 `logging.output_dir`：

```text
eval-results/
├── summary.json
├── trend.csv
├── trend.png
├── cache/
└── LightEval 生成的标准结果和 details 文件
```

- `summary.json` 记录每个 checkpoint 的 iteration、成功或失败、退出码和结果路径。
- `trend.csv` 保存从标准结果 JSON 中提取的数值指标。
- `trend.png` 是类似 loss 曲线的简单连线图，没有置信区间阴影。
- 每个 rank 使用独立 cache，checkpoint 之间不会共享写入中的 Parquet 文件。

模型加载仍走 MindSpeed/Megatron 的 `initialize_megatron` 和 `MegatronModuleForCausalLM.from_pretrained`。当前实现要求 MCore；模型结构由 Megatron checkpoint、训练参数和 layer spec 共同决定。原生 Megatron checkpoint 在参数匹配时可以直接使用；从其他格式转换得到的权重是否保持精度，需要单独对比验证。
