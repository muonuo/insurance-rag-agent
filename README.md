# 安心保 · 保险智能顾问

安心保是一个面向保险咨询的 Agent 演示项目。用户可以查询保险条款及其出处，按年龄、保额和缴费年限试算保费，确认后保存推荐方案，也可以询问理赔流程和查询演示保单的理赔进度。

## 功能

- **条款问答**。先解析目标产品，再在该产品下用向量和 BM25 混合召回，经过 RRF 融合、重排和父块回填后生成回答。前端展示引用，便于核对条款原文。
- **试算与方案**。保费由费率表和业务规则计算，条件缺失时追问。保存方案前需要用户确认，数据库唯一索引防止同一次确认重试时重复保存。
- **多轮咨询**。LangGraph 将请求分派给保险顾问、理赔助手或闲聊流程。PostgreSQL 保存会话和用户画像，Redis 用于近期消息、摘要和检索缓存。
- **会话与断流恢复**。后端通过 SSE 推送处理进度，正式回答经过规则审核后发送。前端切换会话时取消旧请求，提前断流后重新读取消息和待确认状态。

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

## 评测结果

2026 年 12 月 22 日，使用真实 Agent、检索器和评分模型生成了 20 题答题卡。行为检查使用适用的题目，RAGAS 对其中 8 道条款题完成六项评分。六项分数均为 8 题平均值，48 个单题分数已写入 Langfuse。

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

这轮评测发现，自有保单查询有一次走错路由，产品推荐有一次没有查询候选产品。三道合规题均通过规则检查，其中一道由顾问回复拒绝，实际路由与题库预期的人工处理不同。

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
