# 安心保 · 保险智能顾问

安心保是一个面向保险咨询的 Agent 演示项目。用户可以查询保险条款及其出处，按年龄、保额和缴费年限试算保费，确认后保存推荐方案，也可以询问理赔流程和查询演示保单的理赔进度。

## 项目亮点

- **先认准保险产品，再查条款。** 同类保险经常使用相同的条款标题，比如「等待期」或「保险责任」。系统先把用户说的产品名匹配到库里的产品，再在对应条款中做向量和关键词检索。找到相关小节后，会补上周围的条款内容，回答也会带上出处。旧版工具曾因传错产品编号，把小蜜蜂 6 号的问题查到了另一款保险的条款。这次排查推动了产品名匹配的改动。 [案例复盘](agent-service/docs/bad-cases/001-retrieval-wrong-product.md)
- **保费按表算，方案由用户确认。** 咨询中缺少费率表需要的条件时，顾问会继续追问。条件齐了，报价工具按费率表和业务规则计算保费。保存方案时，LangGraph 会暂停等待用户确认，重复提交同一次确认也只保存一份。
- **等待时看得见进度，断线后能找回会话状态。** 网页会显示检索、计算和审核等进度，正式回答通过审核后再发送。连接提前断开时，网页会重新读取会话消息和待确认状态，让用户知道方案是否还在等自己确认。
- **评测能看出问题出在哪一步。** 同一套题库既评估条款有没有查全、回答有没有依据，也单独检查流程走对了没有、工具有没有调用。逐题成绩可结合 Langfuse 追踪定位问题。修改提示词或检索配置后，可以用回归门禁检查成绩是否完整、指标是否跌出基线允许的范围。 [评测说明](agent-service/rag_eval/README.md)

## 可以怎么用

打开网页后，可以从一个具体问题开始，再在同一会话里补充条件或继续追问。

1. **先看保障。** 问「达尔文 12 号的等待期是多久？等待期内确诊重疾怎么处理？」读完回答，可以通过引用核对对应的条款原文。
2. **再算价格。** 问「我 30 岁，想买 30 万保额、分 20 年缴费，能帮我算算吗？」系统会追问费率表所需的其他条件，再给出试算结果。
3. **确认后保存方案。** 对推荐方案满意时，可以按页面提示确认保存。确认后，系统将方案写入数据库。

理赔也可以单独问。比如「申请重疾理赔要准备哪些材料？」会进入理赔指引。想体验进度查询时，可以用演示数据查询已有保单的理赔记录。

## 架构

```mermaid
flowchart LR
    UI[React 聊天界面] --> API[FastAPI]
    API --> Graph[LangGraph 路由与审核]
    Graph --> Agent[保险顾问与理赔助手]
    Agent --> RAG[条款检索]
    RAG --> Milvus[Milvus]
    Agent --> PG[PostgreSQL 业务数据]
    Graph --> PG
    Graph --> Redis[Redis 会话和缓存]
    Graph -. trace 与反馈 .-> LF[Langfuse]
    Eval[离线题库与评分] --> Graph
    Eval -. 评分 .-> LF
```

后端使用 Python 3.14、FastAPI、SQLAlchemy 和 LangGraph。前端使用 React、TypeScript、Vite 和 Ant Design。模型调用使用 DeepSeek 和 DashScope，本地向量模型由 Ollama 提供。

PostgreSQL 保存会话、用户画像和业务记录，Redis 缓存近期消息、会话摘要和检索结果。

### 一次咨询在后台怎么跑

1. **先判断用户想做什么。** FastAPI 接收聊天消息，LangGraph 结合会话上下文，将请求交给保险顾问、理赔助手或闲聊流程。
2. **再查资料或调用业务工具。** 条款问题先识别产品，再把检索范围限定到对应产品。向量检索找意思相近的段落，BM25 补充术语和关键词匹配。两边结果经过排序融合（RRF）和重排后，系统将命中的小段落扩展为更完整的上下文，用于生成回答和展示引用。保费试算则由工具按费率表和业务规则计算。
3. **需要确认时暂停。** 保存方案前，LangGraph 用 `interrupt` 暂停流程，等用户确认再继续。重复提交同一次确认时，数据库唯一索引会防止生成两份方案。
4. **把进度和审核后的回答发回网页。** 网页通过 SSE 接收处理、检索、计算和审核等阶段的进度。切换会话会取消旧请求。如果连接提前断开，网页会重新读取该会话的消息和待确认状态。

## 评测结果

2026 年 12 月 22 日，使用真实 Agent、检索器和评分模型生成了 20 题答题卡。行为检查使用适用的题目，RAGAS 对其中 8 道条款题完成六项评分。六项分数均为 8 题平均值，48 个单题分数已写入 Langfuse。

- **条款问答评分**看系统有没有找到参考答案需要的材料、找到的内容是否相关，以及回答能否从这些材料里得到支持。关键实体召回单独衡量保单条款里的关键名称、数字等信息有没有被检索到。
- **Agent 行为检查**按题库预设的规则核对走了哪个流程、有没有调用预期工具、报价是否匹配，以及是否出现合规要求的处理结果和引用标记。

| 条款问答指标 | 均分 |
| --- | ---: |
| 检索召回 `context_recall` | 0.8667 |
| 检索精度 `context_precision` | 0.8646 |
| 关键实体召回 `context_entity_recall` | 0.4709 |
| 回答忠实度 `faithfulness` | 0.8786 |
| 回答相关性 `answer_relevancy` | 0.8706 |
| 噪声敏感度 `noise_sensitivity`（越低越好） | 0.3378 |

| Agent 行为指标 | 通过题数 |
| --- | ---: |
| 路由准确率 | 18 / 20 |
| 工具命中率 | 10 / 12 |
| 报价校验 | 1 / 1 |
| 合规规则检查 | 3 / 3 |
| 引用标记出现率 | 9 / 9 |

引用标记 9/9 表示九道适用题的回答都出现了引用标记。引用材料是否覆盖参考答案、回答是否得到材料支持，可以结合上面的检索召回和回答忠实度来读。报价只有一道样本，合规规则检查有三道样本。

这轮评测记录了几种具体的失分情况。

- **已持有保单查询**走错了流程，也没有调用查询保单的工具。
- **推荐百万医疗险**只查询了用户画像，没有查候选产品。
- **少儿重疾险承保病种数量**这道题的检索召回和回答忠实度均为 0.50。评测在所需材料的覆盖和回答是否有依据这两项都扣了分。
- **合规题**有一道由顾问直接拒绝，符合行为检查中的合规规则，路由结果与题库预期的人工处理不同。

新版评测会先记录计划判哪些题，再核对题目、题库版本和必需指标。回归门禁在成绩不完整，或指标相对基线退化超过阈值时退出失败。线上抽样、低分归因和用户反馈可在 Langfuse 中关联到对应对话。

[本轮逐题成绩](agent-service/rag_eval/results/experiments/full-20261222-v2.csv) · [判卷计划](agent-service/rag_eval/results/experiments/full-20261222-v2.meta.json) · [评测命令与指标说明](agent-service/rag_eval/README.md) · [问题案例复盘](agent-service/docs/bad-cases/)

## 本地运行

需要 Python 3.14、uv、Node.js、Docker Compose 和 Ollama。以下命令从仓库根目录执行，分终端运行前后端。

1. 启动基础设施。已有远程实例时，可在后端配置中填写对应的 PostgreSQL、Milvus 和 Redis 地址。Compose 镜像配置默认使用轩辕镜像站。

   ```bash
   docker compose -f deploy/docker-compose.yml up -d
   ollama pull qwen3-embedding:0.6b
   ```

2. 在 `agent-service` 下复制 `.env.example` 为 `.env`，按模板配置模型凭据、服务地址和 JWT 密钥。首次运行先入库，再启动后端。已有 PostgreSQL 数据卷时，按需执行初始化 SQL 文件末尾的 V15 方案幂等迁移。

   ```bash
   cd agent-service
   uv sync
   uv run python scripts/ingest_rag.py
   uv run python -m app.main
   ```

3. 在另一终端启动前端。Vite 默认将请求代理到 `127.0.0.1:8001`，可通过前端的 `.env.example` 配置覆盖。

   ```bash
   cd frontend
   npm ci
   npm run dev
   ```

如需 trace 和评分看板，可以运行 `docker compose -f deploy/langfuse-compose.yml up -d`，并在后端环境配置中启用 Langfuse。

## 验证与复跑

```bash
cd agent-service
uv run pytest -q
uv run python -m rag_eval.run baseline --name full-20261222-v2
uv run python -m rag_eval.run build --rebuild
uv run python -m rag_eval.run behavior
uv run python -m rag_eval.run evaluate --metrics full --test-size 1.0 --name local-full
uv run python -m rag_eval.run gate --name local-full
```

- 后端代码和测试位于 [agent-service](agent-service/)，网页位于 [frontend](frontend/)，部署配置位于 [deploy](deploy/)。
- 保险资料用于学习与演示，实际保障和价格以保险公司正式文件为准。人工处理只展示提示，正式投保、支付和客服工单在演示范围之外。
- 出口审核覆盖已配置规则。模型原始输出可能留在会话检查点和追踪记录中，演示请使用测试数据。
