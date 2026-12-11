# GraphRAG RL Project · FV-Graph 2

## 原始文本输入的端到端智能体

新增 `RawGraphAgent`：需求文本和实际已读原文经可训练文本编码器与图网络进入Q策略，由网络选择工具，以及最终候选组合和顺序。部署入口没有结构化条件、事实对象或固定证据门控。训练采用监督预训练与联合强化学习，输出文字由模板排版原文引用。

这是最多2个候选输出的有界合成数值任务原型。完整训练定义、数据变体、对照、能力边界和实测见 `docs/RAW_AGENT.txt`。部署只需原文目录、公开索引和模型：

```powershell
$env:PYTHONPATH='src'
$query=Get-Content examples/raw_agent/query.txt -Raw -Encoding utf8
python -m fvgraph.raw_infer --index examples/raw_agent/index.json --store examples/raw_agent/sources --query "$query" --checkpoint checkpoints/raw_agent/deploy.pt --output runs/raw_answer.json
```

`agent_env.py`是原文工具环境，`agent_model.py`是可训练策略，`agent_runtime.py`仅负责部署；`agent_eval.py`和`agent_train.py`分别负责私有标注评估及训练。两个入口应分别使用对应检查点。以下结构化输入版本作为历史对照保留，其高分不代表原文输入端到端智能体的效果。

## 纯强化学习重训版（2026-12-11）

新增 `fvgraph.qlearning`：停止相对势函数奖励、三步回报、双价值网络、经验回放与慢更新目标网络。已用公开训练数据从头训练，按验证集选择原24维输入版本（`doubleq_base`）；部署种子同样仅按验证集选为19。推理使用神经网络动作价值，不加载规则调度器或条件通过率。

改进方法与公平性说明见 `docs/RL_RETRAINING.txt`；全部训练日志、18个训练实验的权重、冻结清单与分组测试结果位于 `runs/rl_v1/`。训练/比较入口为 `scripts/train_rl.py`、`scripts/compare_rl.py`。PPO、富状态与分支训练候选均保留，最终方法并非按测试集挑选。

```bash
python scripts/train_rl.py --algorithm doubleq_base --seed 19 --epochs 20 --output runs/new_rl/seed19
python -m fvgraph.infer --public examples/grade_free/public.json --store examples/grade_free/sources --checkpoint checkpoints/rl_v1/seed19/value.pt --output runs/pure_rl_inference.json
```

主方法与原算法使用相同训练请求和轮数、相同推理预算，但参数量和梯度更新数增加；不属于等计算量比较。所有结论限于合成任务，最终指标见上述报告。

## 上一版规则调度优化（2026-12-11）

新增 `fvgraph.planning.BudgetAwarePolicy`：仅从训练集事实标注拟合条件通过率，优先检查可能淘汰候选的条件，补齐已有支持的候选，跳过硬冲突及来源组不足的候选，并在更优候选均已解决时停止。原模型权重、24维特征和默认推理行为保持兼容；传入 `planner` 才启用新调度器。

公开测试120题（100题有解）：原FV三个种子的有解NDCG@2均为0.8901、平均读6篇；新调度器及其与三个FV模型的组合均为1.0000、平均读4.975篇。单独调度器即可达到相同结果，收益不能归因为重新训练了强化学习模型。只验证了合成数据。

详细解释、复现命令和适用边界见 `docs/OPTIMIZATION.txt`；冻结参数、基准结果及示例输出见 `reports/optimized/`。运行新对照：

```bash
python scripts/benchmark_planner.py
python -m unittest discover -s tests -v
python -m fvgraph.infer --public examples/grade_free/public.json --store examples/grade_free/sources --checkpoint checkpoints/seed19/value.pt --planner reports/optimized/planner.json --output runs/optimized_inference.json
```

以下为上游项目说明，历史结论和本次新实验应分别阅读。

研究如何用**最终推荐效果，反馈训练 GraphRAG 的搜索决策**。

当前版本为 **FV-Graph 2（2026-12-08）**：已实现跨来源证据账本、停止相对反馈价值、多步搜索训练、独立推理和原 Retriever 回调接口。代码、公开合成任务、小型检查点和历史汇总结果均已整理在本仓库。

当前控制实验能验证“终局反馈确实让模型学到搜索行为”，但**尚未超过最强约束规则，也没有证明图结构不可替代**。真实论文弱测试样本不足，不能据此宣称工业推荐质量提升。

## 1. 核心算法

每一步选择读取、图扩展、直接搜索或停止。模型预测当前动作及后续搜索，相对立即停止，能带来多少最终收益：

```text
反馈价值 F(s, a)
  = E[最终推荐质量 U(L_T) − 后续检索成本 − 当前停止质量 U(L_t)]

F(s, STOP) = 0
```

训练时先真实执行完整轨迹，结束后再评价最终推荐和各个前缀的停止推荐。这个反馈既用于策略更新，也用于动作价值回归。评分和未来事实不进入搜索状态；推理只需要公开索引、来源回调和检查点。

```mermaid
flowchart LR
    A[需求与结构化条件] --> B[图搜索策略]
    B --> C[按需读取原文]
    C --> D[候选与条件证据账本]
    D --> B
    D --> E[最终推荐]
    E --> F[训练期质量反馈]
    F --> G[策略梯度与价值回归]
    G --> B
```

证据按“候选—条件—工况—来源组—原文片段”绑定，保留支持、冲突、未知及矛盾状态。数值条件支持单位换算；重复来源不能制造独立证据。通用自然语言事实抽取需要由调用方提供可信实现。

完整定义见 [算法说明](docs/ALGORITHM.md)，研究过程见 [进展记录](docs/PROGRESS.md)，详细交付见 [14 页实验报告](docs/FV-Graph2_report_20261208.pdf)。

## 2. 快速开始

已验证环境：Python 3.9、NumPy 1.23.5、PyTorch 2.0.0、NetworkX 3.2.1；包声明支持 Python 3.9–3.11。实验可在 CPU 上运行。

```bash
git clone https://github.com/cqy20070511/GraphRAG_RL_Project.git
cd GraphRAG_RL_Project
python -m venv .venv
```

激活环境：Windows PowerShell 使用 `.venv\Scripts\Activate.ps1`；Linux/macOS 使用 `source .venv/bin/activate`。然后安装：

```bash
python -m pip install -e .
```

需要 CPU 专用 PyTorch 时，可先安装 `torch==2.0.0` 的 CPU 发行包，再执行上述命令：

```bash
python -m pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cpu
```

### 核查发布文件与运行测试

```bash
python scripts/check_release.py
python -m unittest discover -s tests -p test_fvgraph.py -v
python scripts/replay_public_benchmark.py
```

公开仓库包含 **16 项 FV 专项测试**。完整本地研究工作区曾通过 58 项回归，其中还包括前几轮检索实现的测试；这两个范围不同。

复放脚本使用公开的 120 条合成测试请求、历史冻结检查点和强规则对照，检查 **1,800 条轨迹**的汇总指标，并独立重算推荐质量。输出保存在 `runs/public_replay.json`。

### 无评分文件推理

```bash
python -m fvgraph.infer --public examples/grade_free/public.json --store examples/grade_free/sources --checkpoint checkpoints/seed19/value.pt --output runs/inference.json
```

这个入口按实际选择读取来源文件，不需要终局评分文件。示例采用可核查的合成数值条件，主要用于验证软件链路。

### 重新训练公开任务

先运行一轮检查训练入口：

```bash
python scripts/train_public.py --epochs 1 --seeds 7 --output runs/smoke
```

再运行完整公开实验：

```bash
python scripts/train_public.py --epochs 20 --seeds 7 19 37 --include-no-feedback
```

新的训练结果写入 `runs/public_train/`，不会覆盖发布的检查点。检查点仅按验证集选择，全部模型冻结后才评价测试集。

**复现口径：**发布的历史模型使用过“合成任务 + 真实论文弱任务”的混合训练；本仓库公开数据只包含合成部分。因此，现有检查点可以准确复放公开测试指标，而仅用公开任务重新训练产生的是一项新实验，不承诺重现混合训练的同一数值。

## 3. 当前实验进展

控制测试共 120 条请求，其中 100 条可解；每题最多读取 6 条原文。下表为发布检查点在冻结测试上的历史结果：

| 方法 | 有解 NDCG@2 | 可解题至少找到一个候选 | 平均原文读取 |
|---|---:|---:|---:|
| 主题全文检索（TF-IDF） | 0.6895 | 83% | 6.000 |
| 条件全文检索（TF-IDF） | 0.6895 | 83% | 5.717 |
| 一步规则 | 0.8901 | 100% | 5.642 |
| 强约束规则 | **0.9149** | 100% | **5.592** |
| FV-Graph 2，三个种子 | 0.8901 | 100% | 6.000 |
| 去掉终局质量反馈 | 0.0000 | 0% | 1.000 |

这说明终局反馈产生了有效学习，但当前学习策略仍未超越强规则。零错误推荐主要来自所有方法共用的证据门控，不能归因为 FV 独有的准确率贡献。

历史真实论文弱测试只有 24 条请求，其中仅 2 条可解；三个主模型有解 NDCG 分别为 0、0.5、0。样本与标注均不足以支持工业有效性结论。其汇总记录保存在 [historical](reports/historical/)，对应原始论文缓存不随代码公开。

本地完整混合测试曾完成 2,160 条轨迹重放、10,150 次读取核查，以及原 Retriever 回调接入验证。公开仓库的复放范围为上面说明的合成子集。

## 4. 仓库结构

```text
src/fvgraph/                 最新算法、证据账本、训练、推理与控制器
src/techmatch_graphrl_a/     保留的原缓存适配依赖
scripts/                    公开任务训练、冻结检查点复放、发布文件核查
tests/test_fvgraph.py        16 项专项测试
configs/public.json         公开实验预算与成本
data/public_synthetic/      192 训练 / 60 验证 / 120 测试合成请求
checkpoints/                seed7、seed19、seed37、no_feedback 小型模型
examples/grade_free/        按来源加载的独立推理示例
reports/public_reference.json 公开子集的历史参考指标
reports/historical/         完整本地实验的汇总与训练记录
docs/                       算法、进展、接入说明及 PDF
```

数据文件中的 `private.jsonl` 是自动生成的合成事实和训练/评测标签，名称表示与策略输入隔离，不是用户隐私数据。公开包不含原始真实论文全文缓存、服务器凭据或完整本机日志。

## 5. 接入自己的 GraphRAG

需要提供 `Graph`、`Request`、以及按来源返回 `Packet` 的加载/抽取回调。来源事实必须保留候选、条件、适用范围、来源组与原文偏移。

```python
from fvgraph.controller import FeedbackValueController

controller = FeedbackValueController(
    graph=public_graph,
    request_factory=structured_request_factory,
    source_loader=verified_source_loader,
    checkpoint="checkpoints/seed19/value.pt",
)

result = controller.retrieve(structured_request)
```

控制器也实现原 `Retriever.query(..., policy_controller=controller)` 回调签名，详见 [接入说明](docs/INTEGRATION.md)。

`fvgraph.experiment`、`fvgraph.iterate`、`fvgraph.verify` 和 `fvgraph.integration` 保留了完整本地研究工作区的历史入口，依赖对应原缓存和归档目录。公开仓库的训练与复放使用 `scripts/` 中的入口。

## 6. 下一阶段研究重点

1. 建立独立的真实需求条件与原文证据标注，补足真实弱任务中可解样本不足的问题。
2. 在同语料、同预算下检验图结构是否带来直接检索找不到或更昂贵的证据。
3. 提高价值预测与停止决策的稳定性，以强规则为质量和成本门槛。

当前版本是可运行研究实现。算法新颖性、概率安全停止、行业泛化和线上性能都需要单独验证。
