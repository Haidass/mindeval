# 本机 LightEval + MindSpeed 使用说明

这份文件只记录当前机器上的临时使用方式、已经完成的验证和后续待办。公共说明仍在 `README.md`，本机路径不会写进程序源码。

## 当前实现思路

checkpoint 和评测配置分开管理：

```text
/mnt/models/00_TRAIN_RES/0721/
├── config.yaml          # 模型结构和 Megatron 加载参数，一份模型只保存一份
├── tokenizer/           # tokenizer，一份模型只保存一份
├── iter_0001000/
├── iter_0002000/
└── iter_0190734/

/home/ywj/lighteval-megatron-work/configs/lighteval_*.yaml
                         # batch、任务、样本数、输出目录等评测参数
```

运行链路如下：

1. `lighteval megatron` 接收 checkpoint 根目录或一个 `iter_*` 目录，以及一份评测 YAML。
2. 传根目录时扫描其中所有 `iter_*`，按 iteration 从小到大排序；`--range START-END` 可以限制范围。
3. 父进程为每个 checkpoint 依次启动一个独立的单节点 `torchrun` worker，不会为每个 checkpoint 重新拉起容器。
4. worker 从根目录 `config.yaml` 读取模型结构，从评测 YAML 读取评测参数，并在运行时生成 checkpoint、tokenizer 和 cache 路径。
5. MindSpeed/Megatron 负责初始化模型和加载原生 checkpoint；LightEval 负责任务、prompt、batch、模型请求、指标和结果保存。
6. 每个 checkpoint 结束后更新 `summary.json`、`trend.csv` 和 `trend.png`，形成类似 loss 曲线的训练过程评测图。

设备号和进程数不在代码中写死。当前真实验收使用单进程、单 NPU、TP1/PP1；通过 `ASCEND_RT_VISIBLE_DEVICES` 选择设备，通过 `--nproc-per-node` 指定运行进程数。

## 本机配置

当前使用的文件：

- checkpoint 根目录：`/mnt/models/00_TRAIN_RES/0721`
- checkpoint 配置：`/mnt/models/00_TRAIN_RES/0721/config.yaml`
- tokenizer：`/mnt/models/00_TRAIN_RES/0721/tokenizer`
- 8 条 PIQA 配置：`/home/ywj/lighteval-megatron-work/configs/lighteval_quick.yaml`
- 默认评测配置：`/home/ywj/lighteval-megatron-work/configs/lighteval_smoke.yaml`
- 本地 PIQA 任务：`/home/ywj/lighteval-megatron-work/tests/integration/local_piqa_task.py`
- 结果目录：`/home/ywj/lighteval-megatron-work/artifacts/`

`lighteval_quick.yaml` 中的关键参数是：

```yaml
model_parameters:
  batch_size: null
tasks:
  tasks: piqa_local|0
  max_samples: 8
```

`batch_size: null` 表示从 128 开始自动探测可执行 batch，显存不足时自动降低。PIQA 每题有两个选项，因此 8 道题最多产生 16 个待打分序列；仅评测 8 道题时，把 batch 设得高于 16 不会继续提速。checkpoint 配置里的 `--micro-batch-size` 是 Megatron 初始化参数，不是 LightEval 的推理 batch。

## 方式一：在现有 verl 容器中运行

进入一个新的容器终端：

```bash
docker exec -it verl bash
```

初始化当前终端的评测环境：

```bash
source /home/ywj/lighteval-megatron-work/env.sh
```

这只修改新终端及其子进程的环境，不会改变已经运行的训练进程。评测开始后仍会占用所选 NPU 的显存和算力，因此不要选择负载过高的设备。

使用 NPU 3，对 `iter_0190734` 评测 8 道 PIQA：

```bash
ASCEND_RT_VISIBLE_DEVICES=3 lighteval megatron \
  --checkpoint-path /mnt/models/00_TRAIN_RES/0721/iter_0190734 \
  --lighteval-config-path /home/ywj/lighteval-megatron-work/configs/lighteval_quick.yaml \
  --nproc-per-node 1
```

只评测一个 checkpoint 时直接传 `iter_*` 路径。评测根目录中的全部 checkpoint：

```bash
ASCEND_RT_VISIBLE_DEVICES=3 lighteval megatron \
  --checkpoint-path /mnt/models/00_TRAIN_RES/0721 \
  --lighteval-config-path /home/ywj/lighteval-megatron-work/configs/lighteval_smoke.yaml \
  --nproc-per-node 1
```

评测指定 iteration 范围：

```bash
ASCEND_RT_VISIBLE_DEVICES=3 lighteval megatron \
  --checkpoint-path /mnt/models/00_TRAIN_RES/0721 \
  --lighteval-config-path /home/ywj/lighteval-megatron-work/configs/lighteval_smoke.yaml \
  --nproc-per-node 1 \
  --range 1000-50000
```

## 方式二：使用本机 daily 镜像

本机已有镜像 `lighteval-megatron:daily`。它用于日常临时评测，基于本机已验证环境构建，不是可搬运的分发镜像。且无法与其他docker共用显卡。

在宿主机进入工作目录并启动一个用完即删的交互容器：

```bash
cd /home/ywj/lighteval-megatron-work
docker compose run --rm lighteval
```

Compose 会把 8 张 NPU 暴露给容器，但不会替评测选择设备。镜像 entrypoint 已加载 CANN、MindSpeed 和 LightEval 环境，进入后直接运行：

```bash
ASCEND_RT_VISIBLE_DEVICES=3 lighteval megatron \
  --checkpoint-path /mnt/models/00_TRAIN_RES/0721/iter_0190734 \
  --lighteval-config-path /home/ywj/lighteval-megatron-work/configs/lighteval_quick.yaml \
  --nproc-per-node 1
```

根目录全量和范围评测命令与 `verl` 容器相同。容器退出后由 `--rm` 删除；checkpoint 以只读方式挂载，结果保存在宿主机的 `lighteval-megatron-work/artifacts` 中。

## NLTK 离线超时

PIQA 不依赖 NLTK，但当前 LightEval 任务注册器会在启动时导入无关的 IFEval 任务，进而尝试下载 `punkt` 和 `punkt_tab`。离线容器中可能等待到超时。

当前 PIQA 可以在容器里用离线占位绕过：

```bash
mkdir -p /home/ywj/lighteval-megatron-work/artifacts/nltk_data/tokenizers/punkt
mkdir -p /home/ywj/lighteval-megatron-work/artifacts/nltk_data/tokenizers/punkt_tab
export NLTK_DATA=/home/ywj/lighteval-megatron-work/artifacts/nltk_data
```

这个办法只用于不调用 NLTK 的 PIQA。IFEval、BLEU 等真正依赖 NLTK 的任务必须准备完整的离线 NLTK 数据。

## 输出

输出位置由评测 YAML 的 `logging.output_dir` 决定。8 条 smoke 当前写入：

```text
/home/ywj/lighteval-megatron-work/artifacts/quick-results/
├── summary.json
├── trend.csv
├── trend.png
├── cache/
└── LightEval 标准结果和 details 文件
```

批量评测过程中每完成一个 checkpoint 就覆盖更新汇总和趋势图，因此中途停止时仍保留已经完成的点。

## 多模型验证

多模型资产、转换脚本、配置、日志和结果都位于：

```text
/home/ywj/lighteval-megatron-work/model-compat/
```

完整报告见 `model-compat/WORK_REPORT_ZH.md`。当前动态验证范围是单进程、单 NPU、TP1/PP1、串行执行。

Nanotron 官方注册的三个配置家族均完成了一个代表 checkpoint 的执行验证：

| 配置家族 | 代表模型 | 当前结论 |
|---|---|---|
| `LlamaConfig` | SmolLM2-135M | 转换、loader、四类方法和两样本 CLI 通过 |
| `Qwen2Config` | Qwen2.5-0.5B | 转换、loader、四类方法和两样本 CLI 通过 |
| `Starcoder2Config` | StarCoder2-3B | 执行链路通过；严格短序列 logits parity 失败 |

扩展验证共实际运行了 6 个固定 checkpoint：

- SmolLM2-135M
- Qwen2.5-0.5B
- InternLM2-1.8B
- Gemma2-2B
- BLOOM-560M
- StarCoder2-3B

六个 checkpoint 均走通 HF 权重转 Megatron-MCore、MindSpeed loader、LightEval 四类方法和两样本 PIQA CLI。这里证明的是固定模型、固定软件栈下的结构和执行兼容，不能推导同家族所有尺寸和变体都支持，也不能声明 HF 与 Megatron 数值等价。

模型专用转换和适配仍放在 `model-compat` 工作区，不写入 LightEval 通用评测代码。Llama、Qwen2、InternLM2 复用已有 MindSpeed mapping；Gemma2 使用显式 spec；BLOOM 和 StarCoder2 使用工作区窄适配器。

## 当前已验证

- Qwen3-143M 原生 Megatron checkpoint 可以由根目录配置直接加载。
- `iter_0190734` 单 NPU、8 条 PIQA 端到端评测成功。
- 根目录 checkpoint 扫描、范围选择、逐 checkpoint 串行 worker 和趋势图输出已走通。
- 设备选择由运行命令控制，不在后端代码中固定 NPU 编号。
- 在新 `docker exec` 终端中加载 `env.sh` 不会改变已经运行的训练进程环境。

## TODO

- 修改训练流程，在 checkpoint 根目录自动保存最终生效的 `config.yaml` 和 tokenizer；每个 `iter_*` 不重复保存模型结构。
- 让任务注册器只加载指定任务，彻底去掉 PIQA 启动时无关的 NLTK 下载和占位绕过。
- 后续将 `piqa_local` 替换为稳定的内置或正式离线任务配置；当前保留作为本机测试任务。
- 增加 PIQA 以外的标准测试集，覆盖常识推理、知识问答、数学、代码和生成类任务，避免只用单一任务判断训练效果。
- 将测试集文件、固定版本、来源和校验信息统一存入团队可访问的数据仓库；LightEval 通过外部 YAML 或 custom task 配置访问，不把测试数据和机器路径写入程序源码。
- 将 daily 镜像改造成可分发版本：使用可复现的基础镜像，安装固定版本的 MindSpeed/Megatron，移除本机挂载路径依赖。
- 验证多进程以及 TP/PP/CP 等并行推理、跨 rank 请求处理和结果聚合；当前不要把单卡成功解释为多卡支持。
- 为 SmolLM2、Qwen2.5、InternLM2、Gemma2 和 BLOOM 增加同口径 HF/Megatron logits parity；继续定位 StarCoder2 的数值差异。
