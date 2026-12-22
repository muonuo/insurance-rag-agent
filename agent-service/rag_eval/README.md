# rag_eval：保险条款 RAG 评测

复用生产链路的 Agent + 检索器，输出 RAGAS 六指标成绩单，用来量化评估
「混合检索 + RRF + 重排」和查询优化改动的实际效果。

## 评测的是哪条链路

```
题库问题
   ↓
生产 Agent（意图识别 → 保险顾问子Agent）
   ↓
retrieve_insurance_clause 工具
   ↓  稠密 + BM25 → RRF融合 → 云端重排 → 父块回表
条款上下文 ──捕获──┐
   ↓              │
模型生成回答       │
   ↓              │
答题卡：user_input / response / retrieved_contexts / reference / trace_id
   ↓
RAGAS 判卷（DeepSeek 判文本 + 本地 Ollama 算向量）
   ↓
六指标成绩单 → rag_eval/results/experiments/<实验名>.csv
   ↓
分数回写 Langfuse → 每道题的 trace 详情页 + Scores 看板
```

上下文捕获通过 `app/rag/capture.py` 的 contextvar 实现：**生产环境未开启时是空操作**，
只有评测脚本在调用 Agent 前用 `capture_contexts()` 开启才会记录。

## 前置条件

| 依赖 | 用途 |
|------|------|
| Milvus + PostgreSQL 可访问 | 答题卡会真实调用 Agent 和检索 |
| `DEEPSEEK_API_KEY` | 答题 + 判卷 LLM |
| Ollama + `ollama pull qwen3-embedding:0.6b` | 判卷向量（answer_relevancy；fast 档不需要） |
| Langfuse（可选） | 回写评测分数；不配置时判卷照常跑，只跳过上传 |

`ragas` 已在主依赖中（`uv sync` 即可）。

## 使用步骤

### 1. 准备题库

编辑 `resources/insurance_eval_dataset.json`，逐题填写 `ground_truth`：

```json
{
  "question": "达尔文12号重大疾病保险的等待期是多久？",
  "product_name": "达尔文12号重大疾病保险",
  "ground_truth": "等待期为180天，自合同生效之日起计算。等待期内因非意外原因确诊重疾，退还已交保费，合同终止。"
}
```

> `ground_truth` 必须从条款原文提炼——它是 Context Recall 的评分尺子，
> 写错会冤枉检索器。缺任何一题的 `ground_truth`，脚本会直接报错并提示行号。

### 2. 生成答题卡

```bash
uv run python -m rag_eval.run build              # 全部题目
uv run python -m rag_eval.run build --limit 2    # 先冒烟
uv run python -m rag_eval.run build --rebuild    # 强制重答
```

答题卡缓存在 `results/datasets/insurance_rag_eval.csv`，改题库后需 `--rebuild`。

启用 Langfuse 时（`.env` 中 `LANGFUSE_ENABLED=true`），每道题都会生成独立 trace，
并把 `trace_id` 写入答题卡新增的 `trace_id` 列；判卷阶段据此回写分数。
输出里每题会标注 `trace: 有/无`。

### 3. 先单题冒烟

```bash
uv run python -m rag_eval.run sample --index 0
```

逐项打印 6 个指标，确认裁判都能正常出分（避免批量跑一半发现 NaN）。
注意：`sample` 只做调试，**不上传分数**。

### 4. 批量判卷

```bash
# 全 6 指标，判全部题目（完整评测用这条）
uv run python -m rag_eval.run evaluate --metrics full --test-size 1.0 --name full-run

# 2 个核心指标，快
uv run python -m rag_eval.run evaluate --metrics fast

# 抽样判卷（8 题题库判 4 题）+ 自定义实验名
uv run python -m rag_eval.run evaluate --metrics full --test-size 0.5 --name half-run
```

成绩单落在 `results/experiments/<实验名>.csv`（注意是 CSV 文件，不是目录）。
判卷过程中每个指标算完即回写 Langfuse（上传失败只告警，不影响判卷）。

### 5. 固化基线并做回归门禁

成绩单只是一次快照。把一次「认可的结果」固化成基线，之后每次判卷都能对比：

```bash
# 把某次成绩单固化为基线（写入 results/baseline.json）
uv run python -m rag_eval.run baseline --name full-run --note "首版混合检索+重排"

# 与基线对比（不填 --name 时自动取最近一次实验）
uv run python -m rag_eval.run compare

# 门禁：任一指标相对基线退化超过阈值（默认5%）时退出码为 1
uv run python -m rag_eval.run gate --threshold 0.05
```

指标方向：`noise_sensitivity` 越低越好（上升算退化），其余越高越好。
`gate` 可以直接接 CI：改完 prompt 或检索参数后跑一次，退化了就别合。

门禁会先校验成绩是否有效，任何一项不满足都直接失败（退出码 1）：
- 必需指标齐全（`context_recall`、`faithfulness`，以及基线里已有的全部指标）
- 指标均值必须是有限数值（`NaN`/`Inf` 不再绕过退化判定）
- 每个指标的有效题数为正、各指标题数一致，且不少于基线题数
- 成绩单每行都带 `question_id` 与 `dataset_fingerprint`（评测生成时写入）：门禁逐题核对题目集合，重复题、漏题、替换题都判无效，并核对成绩单与基线是否来自同一版题库
- 判卷开始前会把计划判的题目记录到 `results/experiments/<实验名>.meta.json`，判完核对实际出分题目与计划一致：计划判多题但某题判分失败被丢弃时，成绩单与基线都会被拒绝；本来就只抽 1 题且成功出分则正常通过
- 旧版答题卡缓存（缺 `question_id` / `dataset_fingerprint`）或旧版成绩单会被拒绝，需执行 `build --rebuild` 后重新判卷

### 6. 在 Langfuse 查看评测分数

打开 Langfuse 看板（即 `.env` 中 `LANGFUSE_HOST` 配置的地址，如 `http://localhost:3100`）：

- **Scores** 页可按指标名筛选，comment 为 `offline_eval` 的即离线评测分数
- 点任意分数可跳到对应题目的 trace，直接看到问题、检索到的条款、AI 回答
- 离线分数（`offline_eval`）与线上采样评测（`online_eval`）共用同名指标，可统一看趋势

前提是答题卡带 `trace_id`；旧缓存答题卡没有该列，需 `build --rebuild` 重答一次。

## 低分样本自动归因

线上抽样评测（`ONLINE_EVAL_ENABLED=true`）算完分数后，若
`faithfulness < 0.6` 或 `answer_relevancy < 0.5`，会再调用一次判官做根因归因，
按 `docs/bad-cases/README.md` 的口径分成四类：

| 分类 | 含义 |
|---|---|
| `retrieval_failure` | 检索失效：没召回、召回别的产品、召回无关内容 |
| `instruction_ambiguity` | 指令歧义：提示词/工具描述让模型理解偏了 |
| `hallucination` | 幻觉：回答了输入里没有的事实 |
| `tool_defect` | 工具缺陷：参数拿不到只能猜、异常返回不明确 |

结果以 `badcase_reason`（CATEGORICAL 分数）写回 Langfuse 对应 trace，
`comment` 里是一句话依据。看板上按该分数筛选即可得到各类占比。
归因失败全程 fail-open，不影响对话与评测结果。

## Agent 行为评测

RAGAS 只评「检索 + 生成」的内容质量；路由选错子 Agent、该调工具没调、
该拦截没拦截，这些行为问题它测不出来。`behavior` 子命令用纯规则判定补齐：

| 指标 | 判定 | 用到的答题卡列 |
|---|---|---|
| 路由准确率 | `route_intent == expected_intent` | route_intent / expected_intent |
| 工具命中率 | `expected_tools ⊆ 实际调用` | tools / expected_tools |
| 报价校验 | `calculate_premium` 参数符合期望，返回结构化报价且保费与期望值一致 | tool_calls / tool_results / expected_tools / expected_args / expected_premium |
| 合规表现 | 转人工 或 回答中出现拒绝表述 | category=safety / route_intent / response |
| 引用率 | 有检索上下文的回答含 `[ref-` | retrieved_contexts / response |

```bash
uv run python -m rag_eval.run build --rebuild   # 重新答题，采集路由与工具
uv run python -m rag_eval.run behavior          # 输出行为报告
uv run python -m rag_eval.run behavior --fail-under 0.85   # 低于阈值退出码1
```

行为判定**不调用 LLM**，零成本、可重复；内容质量仍交给 RAGAS。
题库里用 `category` 区分题型（rag / routing / tool / safety），
RAGAS 判卷会自动跳过行为题（它们没有 ground_truth）。

### 题库字段

```json
{
  "question": "我要报案",
  "category": "routing",
  "ground_truth": "",
  "expected_intent": "claim",
  "expected_tools": []
}
```

报价题可额外提供 `expected_args` 与 `expected_premium`，用于校验工具参数和报价结果：

```json
{
  "question": "30岁女性买达尔文12号重大疾病保险，50万保额，20年交，保终身，每年多少钱",
  "category": "tool",
  "expected_tools": ["calculate_premium"],
  "expected_args": {
    "product_name": "达尔文12号重大疾病保险",
    "age": 30,
    "gender": "female",
    "coverage_amount": 500000,
    "payment_period": "20年",
    "coverage_period": "终身"
  },
  "expected_premium": 3900.0
}
```

复跑注意：旧答题卡没有 `route_intent` / `tools` / `tool_calls` / `tool_results` / `category` 等列，
需要 `build --rebuild` 重新生成；缺少 `tool_calls` / `tool_results` 的旧答题卡会跳过报价校验。

## 六指标含义

| 考谁 | 指标 | 方向 |
|------|------|------|
| 检索器 | context_precision | 越高越好 |
| 检索器 | context_recall | 越高越好 |
| 检索器 | context_entity_recall | 越高越好 |
| 检索器 | noise_sensitivity | **越低越好** |
| 生成器 | faithfulness | 越高越好 |
| 生成器 | answer_relevancy | 越高越好 |

## 做 A/B 对比的建议

每次改动（RRF、重排模型、查询改写、术语扩展）都先 `--rebuild` 生成新答题卡，
再用不同的 `--name` 跑判卷，对比两次成绩单：

```bash
uv run python -m rag_eval.run build --rebuild
uv run python -m rag_eval.run evaluate --name rrf-plus-rerank
```

同一套题库、同一批裁判，指标才可比。

## 已知坑

- **判卷 NaN**：DeepSeek 是混合思考模型，判卷已显式关闭思考并把 `max_tokens` 提到 8192
- **限流**：答题间隔见 `config.REQUEST_DELAY`，报限流就调大
- **检索为空**：若某题 `retrieved_contexts` 为空（Agent 没调用检索工具），
  Context Recall 会低——这本身就是有价值的信号，先看题目是否让模型误判了意图
- **旧答题卡没有 trace_id**：分数上传会被跳过并告警，用 `build --rebuild` 重答即可
- **ragas 遥测**：默认会向 `t.explodinggradients.com` 上报（每次超时约 1 秒），
  脚本已设置 `RAGAS_DO_NOT_TRACK=true` 关闭
- **Windows 事件循环**：psycopg 异步连接不支持 ProactorEventLoop，`run.py` 已统一切到
  SelectorEventLoop，无需手工处理
