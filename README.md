<p align="center">
  <br/>
    <img alt="lighteval library logo" src="./assets/lighteval-doc.svg" width="376" height="59" style="max-width: 100%;">
  <br/>
</p>


<p align="center">
    <i>Your go-to toolkit for lightning-fast, flexible LLM evaluation, from Hugging Face's Leaderboard and Evals Team.</i>
</p>

<div align="center">

[![Tests](https://github.com/huggingface/lighteval/actions/workflows/tests.yaml/badge.svg?branch=main)](https://github.com/huggingface/lighteval/actions/workflows/tests.yaml?query=branch%3Amain)
[![Quality](https://github.com/huggingface/lighteval/actions/workflows/quality.yaml/badge.svg?branch=main)](https://github.com/huggingface/lighteval/actions/workflows/quality.yaml?query=branch%3Amain)
[![Python versions](https://img.shields.io/pypi/pyversions/lighteval)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/huggingface/lighteval/blob/main/LICENSE)
[![Version](https://img.shields.io/pypi/v/lighteval)](https://pypi.org/project/lighteval/)

</div>

---

<p align="center">
  <a href="https://huggingface.co/docs/lighteval/main/en/index" target="_blank">
    <img alt="Documentation" src="https://img.shields.io/badge/Documentation-4F4F4F?style=for-the-badge&logo=readthedocs&logoColor=white" />
  </a>
  <a href="https://huggingface.co/spaces/OpenEvals/open_benchmark_index" target="_blank">
    <img alt="Open Benchmark Index" src="https://img.shields.io/badge/Open%20Benchmark%20Index-4F4F4F?style=for-the-badge&logo=huggingface&logoColor=white" />
  </a>
</p>

---

**Lighteval** is your *all-in-one toolkit* for evaluating LLMs across multiple
backends—whether your model is being **served somewhere** or **already loaded in memory**.
Dive deep into your model's performance by saving and exploring *detailed,
sample-by-sample results* to debug and see how your models stack-up.

*Customization at your fingertips*: letting you either browse all our existing tasks and [metrics](https://huggingface.co/docs/lighteval/metric-list) or effortlessly create your own [custom task](https://huggingface.co/docs/lighteval/adding-a-custom-task) and [custom metric](https://huggingface.co/docs/lighteval/adding-a-new-metric), tailored to your needs.


## Available Tasks

Lighteval supports **1000+ evaluation tasks** across multiple domains and
languages. Use [this
space](https://huggingface.co/spaces/OpenEvals/open_benchmark_index) to find what
you need, or, here's an overview of some *popular benchmarks*:


### 📚 **Knowledge**
- **General Knowledge**: MMLU, MMLU-Pro, MMMU, BIG-Bench
- **Question Answering**: TriviaQA, Natural Questions, SimpleQA, Humanity's Last Exam (HLE)
- **Specialized**: GPQA, AGIEval, LEXam

### 🧮 **Math and Code**
- **Math Problems**: GSM8K, GSM-Plus, MATH, MATH500
- **Competition Math**: AIME24, AIME25
- **Multilingual Math**: MGSM (Grade School Math in 10+ languages)
- **Coding Benchmarks**: LCB (LiveCodeBench)

### 🎯 **Chat Model Evaluation**
- **Instruction Following**: IFEval, IFEval-fr
- **Reasoning**: MUSR, DROP (discrete reasoning)
- **Long Context**: RULER
- **Dialogue**: MT-Bench
- **Holistic Evaluation**: HELM, BIG-Bench

### 🌍 **Multilingual Evaluation**
- **Cross-lingual**: XTREME, Flores200 (200 languages), XCOPA, XQuAD
- **Language-specific**:
  - **Arabic**: ArabicMMLU
  - **Filipino**: FilBench
  - **French**: IFEval-fr, GPQA-fr, BAC-fr
  - **German**: German RAG Eval, SwiLTra-Bench
  - **Serbian**: Serbian LLM Benchmark, OZ Eval
  - **Turkic**: TUMLU (9 Turkic languages)
  - **Chinese**: CMMLU, CEval, AGIEval
  - **Russian**: RUMMLU, Russian SQuAD
  - **Kyrgyz**: Kyrgyz LLM Benchmark
  - **And many more...**

### 🧠 **Core Language Understanding**
- **NLU**: GLUE, SuperGLUE, TriviaQA, Natural Questions
- **Commonsense**: HellaSwag, WinoGrande, ProtoQA
- **Natural Language Inference**: XNLI
- **Reading Comprehension**: SQuAD, XQuAD, MLQA, Belebele


## ⚡️ Installation

> **Note**: lighteval is currently *completely untested on Windows*, and we don't support it yet. (*Should be fully functional on Mac/Linux*)

```bash
pip install lighteval
```

Lighteval allows for *many extras* when installing, see [here](https://huggingface.co/docs/lighteval/installation) for a **complete list**.

If you want to push results to the **Hugging Face Hub**, add your access token as
an environment variable:

```shell
hf auth login
```

## 🚀 Quickstart

Lighteval offers the following entry points for model evaluation:

- `lighteval eval`: Evaluation models using [inspect-ai](https://inspect.aisi.org.uk/) as a backend (prefered).
- `lighteval accelerate`: Evaluate models on CPU or one or more GPUs using [🤗
  Accelerate](https://github.com/huggingface/accelerate)
- `lighteval nanotron`: Evaluate models in distributed settings using [⚡️
  Nanotron](https://github.com/huggingface/nanotron)
<!-- BEGIN MINDSPEED MEGATRON: BACKEND ENTRY -->
- `lighteval megatron`: Evaluate native Megatron checkpoints on Ascend NPU through MindSpeed/MindSpeed-LLM.
<!-- END MINDSPEED MEGATRON: BACKEND ENTRY -->
- `lighteval vllm`: Evaluate models on one or more GPUs using [🚀
  VLLM](https://github.com/vllm-project/vllm)
- `lighteval sglang`: Evaluate models using [SGLang](https://github.com/sgl-project/sglang) as backend
- `lighteval endpoint`: Evaluate models using various endpoints as backend
  - `lighteval endpoint inference-endpoint`: Evaluate models using Hugging Face's [Inference Endpoints API](https://huggingface.co/inference-endpoints/dedicated)
  - `lighteval endpoint tgi`: Evaluate models using [🔗 Text Generation Inference](https://huggingface.co/docs/text-generation-inference/en/index) running locally
  - `lighteval endpoint litellm`: Evaluate models on any compatible API using [LiteLLM](https://www.litellm.ai/)
  - `lighteval endpoint inference-providers`: Evaluate models using [HuggingFace's inference providers](https://huggingface.co/docs/inference-providers/en/index) as backend

Did not find what you need ? You can always make your custom model API by following [this guide](https://huggingface.co/docs/lighteval/main/en/evaluating-a-custom-model)
- `lighteval custom`: Evaluate custom models (can be anything)

Here's a **quick command** to evaluate using a remote inference service:

```shell
lighteval eval "hf-inference-providers/openai/gpt-oss-20b" gpqa:diamond
```

Or use the **Python API** to run a model *already loaded in memory*!

```python
from transformers import AutoModelForCausalLM

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters


MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"
BENCHMARKS = "gsm8k"

evaluation_tracker = EvaluationTracker(output_dir="./results")
pipeline_params = PipelineParameters(launcher_type=ParallelismManager.NONE, max_samples=2)

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto")
config = TransformersModelConfig(model_name=MODEL_NAME, batch_size=1)
model = TransformersModel.from_model(model, config)

pipeline = Pipeline(
    model=model,
    pipeline_parameters=pipeline_params,
    evaluation_tracker=evaluation_tracker,
    tasks=BENCHMARKS,
)

results = pipeline.evaluate()
pipeline.show_results()
results = pipeline.get_results()
```

<!-- BEGIN MINDSPEED MEGATRON: GUIDE -->
## MindSpeed / Megatron checkpoint 评测

这个 fork 增加了 `lighteval megatron` 后端，可通过 MindSpeed/MindSpeed-LLM 直接评测昇腾 NPU 上的原生 Megatron checkpoint，不需要先转换成 Hugging Face 或 safetensors。

### 安装边界

先准备版本相互匹配的 CANN、PyTorch、torch-npu、MindSpeed Core、MindSpeed-LLM 和 Megatron Core，再从源码安装 LightEval 侧依赖：

```bash
pip install -e ".[megatron]"
```

`megatron` extra 不会安装或替换上述 NPU 运行栈。

### Checkpoint 根目录

同一模型的结构配置和 tokenizer 在根目录各保存一份，每个 `iter_*` 目录只保存权重：

```text
checkpoint-root/
├── config.yaml
├── tokenizer/
├── iter_0001000/
├── iter_0002000/
└── iter_0003000/
```

根目录的 `config.yaml` 只保存模型结构、layer spec 和 Megatron 加载参数：

```yaml
model_parameters:
  megatron_argv:
    - --use-mcore-models
    - --tensor-model-parallel-size
    - "1"
    - --pipeline-model-parallel-size
    - "1"
    # 继续填写训练时最终生效的模型参数和 layer spec
```

评测参数单独放在一份外部 YAML 中：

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
  tasks: "lighteval|piqa|0"
  max_samples: null
```

运行时会根据根目录和选中的 checkpoint 自动定位 `config.yaml`、`tokenizer/` 和 `iter_*`，并生成对应的模型名、checkpoint ID 与 cache 路径。

### 运行

传 checkpoint 根目录时，默认按 iteration 从小到大评测全部 `iter_*`：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 lighteval megatron \\
  --checkpoint-path /path/to/checkpoint-root \\
  --lighteval-config-path /path/to/eval.yaml \\
  --nproc-per-node 1
```

使用 `--range START-END` 评测包含首尾的 iteration 范围：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 lighteval megatron \\
  --checkpoint-path /path/to/checkpoint-root \\
  --lighteval-config-path /path/to/eval.yaml \\
  --nproc-per-node 1 \\
  --range 1000-50000
```

只评测一个 checkpoint 时，将 `--checkpoint-path` 直接指向对应的 `iter_*` 目录。

### 输出与当前范围

输出位置由评测 YAML 的 `logging.output_dir` 决定。除 LightEval 标准结果和 details 文件外，批量评测还会持续更新：

- `summary.json`：每个 checkpoint 的 iteration、状态、退出码和结果路径；
- `trend.csv`：从标准结果中提取的数值指标；
- `trend.png`：按 checkpoint iteration 绘制的指标连线图；
- `cache/`：按 checkpoint 和 rank 隔离的缓存。

设备和进程数由运行命令指定，不在后端代码中固定。当前真实验证范围是 MCore、单 NPU、`--nproc-per-node 1`、TP1/PP1；多进程以及 TP/PP/CP 等并行推理仍需单独验证。

本机容器、绝对路径、离线任务和已完成模型验证记录见 [README_LOCAL.md](./README_LOCAL.md)。
<!-- END MINDSPEED MEGATRON: GUIDE -->
## 🙏 Acknowledgements

Lighteval took inspiration from the following *amazing* frameworks: Eleuther's [AI Harness](https://github.com/EleutherAI/lm-evaluation-harness) and Stanford's
[HELM](https://crfm.stanford.edu/helm/latest/). We are grateful to their teams for their **pioneering work** on LLM evaluations.

We'd also like to offer our thanks to all the community members who have contributed to the library, adding new features and reporting or fixing bugs.

## 🌟 Contributions Welcome 💙💚💛💜🧡

**Got ideas?** Found a bug? Want to add a
[task](https://huggingface.co/docs/lighteval/adding-a-custom-task) or
[metric](https://huggingface.co/docs/lighteval/adding-a-new-metric)?
Contributions are *warmly welcomed*!

If you're adding a **new feature**, please *open an issue first*.

If you open a PR, don't forget to **run the styling**!

```bash
# For basic development (code quality, tests)
pip install -e ".[dev]"

# Or for GPU/vllm development and slow tests
pip install -e ".[dev-gpu]"

pre-commit install
pre-commit run --all-files
```
## 📜 Citation

```bibtex
@misc{lighteval,
  author = {Habib, Nathan and Fourrier, Clémentine and Kydlíček, Hynek and Wolf, Thomas and Tunstall, Lewis},
  title = {LightEval: A lightweight framework for LLM evaluation},
  year = {2023},
  version = {0.11.0},
  url = {https://github.com/huggingface/lighteval}
}
```
