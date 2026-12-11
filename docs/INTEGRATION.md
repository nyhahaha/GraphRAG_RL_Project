# 接入自己的 GraphRAG

## 必要输入

`fvgraph.environment.Graph` 包含来源元数据、实体倒排表、实体邻接、给定查询的索引排序和来源实体映射。`Request` 提供结构化条件、候选公开偏好、输出个数及来源组要求。

来源加载器在实际选择 READ 时返回：

```python
from fvgraph.evidence import Packet, Fact

packet = Packet(
    source_id="leaf_1",
    text=original_text,
    facts=(
        Fact(
            candidate="candidate_A", key="temperature",
            value=160, unit="C", start=quote_start, end=quote_end,
            context="specified_process",
        ),
    ),
)
```

原文区间必须实际包含数字和单位，候选归属和工况必须与索引/条件相符。上例只是接口说明；抽取器需要独立语义验证。

## 控制器

```python
from fvgraph.controller import FeedbackValueController

controller = FeedbackValueController(
    public_graph,
    structured_request_factory,
    verified_source_loader,
    "checkpoints/seed19/value.pt",
)
result = controller.retrieve(request, allowed_source_ids=None)
```

`result` 包含推荐、证据、状态、轨迹与实际读取计数。`allowed_source_ids=set()` 屏蔽全部来源，`None` 表示不限制。

## 原 Retriever 回调

已有 `policy_controller` 钩子的工作副本可以这样调用：

```python
result = retriever.query(
    full_query,
    policy_controller=controller,
    allowed_chunk_ids=None,
    max_chunk_setting=6,
)
```

控制器检查需求与结构化请求一致、实际原文属于 `source_tree`，并保留来源锚点。上下文容纳不了完整多来源证明时返回 `insufficient_context_budget`，不会静默截断后继续给出确认。

原 Retriever 的服务器模型、spaCy/FAISS 初始化和前后端不包含在公开演示中。本地历史接入验证执行实际方法体，并对 NLP 提取做测试桩替换；这些验证范围见历史汇总报告。

## 无标签独立推理

`examples/grade_free/public.json` 包含公开需求和索引；`sources/` 每个文件对应一个来源。`fvgraph.infer` 只在实际读取时加载对应文件，检查点和终局评估器完全分离。

可替换文件加载器为数据库读取与经审查的事实抽取服务；终局评估器只在训练/评测轨迹结束后使用。
