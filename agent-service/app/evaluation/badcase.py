"""Bad-case 自动归因。

线上评测只能告诉"这条回答分数低"，不能说明"为什么低"。这里把低分样本
连同用户问题、检索到的条款、系统回答、路由决策一起交给判官，归到
docs/bad-cases/README.md 已约定的四类根因上，并写回 Langfuse：

- retrieval_failure   检索失效：没检索到 / 检索到别的产品 / 召回无关
- instruction_ambiguity 指令歧义：提示词或工具描述让模型理解偏了
- hallucination       幻觉：回答了输入里没有的事实
- tool_defect         工具缺陷：参数拿不到只能猜、异常返回不明确

全部失败都 fail-open：归因是分析手段，绝不能影响对话。
"""

import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.logging import get_logger
from app.core.observability import get_langfuse_client

logger = get_logger(__name__)

SCORE_REASON = "badcase_reason"
SCORE_COMMENT_SOURCE = "auto_attribution"

# 归因用的判官模型与在线评测保持一致，低温、限长
MAX_CONTEXT_CHARS = 6000
MAX_DETAIL_CHARS = 200

BadcaseReason = Literal[
    "retrieval_failure",
    "instruction_ambiguity",
    "hallucination",
    "tool_defect",
    "none",
]

SYSTEM_PROMPT = """
你是保险客服系统的 bad-case 归因判官。给定用户问题、检索到的条款片段、
系统回答和路由决策，判断这次回答属于哪一类问题。

分类定义：
- retrieval_failure：该检索的内容没检索到、检索到了别的产品、召回内容与问题无关
- instruction_ambiguity：提示词或工具描述有歧义导致模型理解偏差
  （该调用工具却没有调用、信息不足却直接作答、输出格式不符要求）
- hallucination：回答包含给定材料中没有的事实（条款、金额、称呼、历史）
- tool_defect：工具参数设计或实现有问题（关键参数拿不到只能猜、异常返回不明确）
- none：没有明显问题

要求：
1. 只依据给定材料判断，不要推测材料之外的信息。
2. detail 用一句话说明判断依据，不超过 50 字。
3. confidence 为 0-1 的置信度；材料不足以判断时给 none 并降低置信度。
""".strip()


class BadcaseJudgement(BaseModel):
    """判官的归因输出"""

    reason: BadcaseReason = Field(description="根因分类")
    detail: str = Field(description="一句话说明判断依据")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


@dataclass(frozen=True)
class BadcaseResult:
    reason: str
    detail: str
    confidence: float


_judge: Any | None = None
_judge_failed = False


def _get_judge():
    """惰性构建判官；失败后只降级一次，不反复重试"""

    global _judge, _judge_failed
    if _judge is not None or _judge_failed:
        return _judge
    try:
        from langchain.chat_models import init_chat_model

        model = init_chat_model(
            settings.llm.chat_model,
            api_key=settings.llm.api_key,
            extra_body={"thinking": {"type": "disabled"}},
            max_tokens=600,
        )
        _judge = model.with_structured_output(BadcaseJudgement)
    except Exception:
        _judge_failed = True
        logger.exception("Bad-case判官初始化失败，归因降级为关闭")
    return _judge


def _prepare_contexts(contexts: list[str]) -> list[str]:
    """去重并限制总长度，避免判官输入过长"""

    seen: set[str] = set()
    prepared: list[str] = []
    total = 0
    for raw in contexts:
        text = (raw or "").strip()
        if not text or text in seen:
            continue
        remaining = MAX_CONTEXT_CHARS - total
        if remaining <= 0:
            break
        prepared.append(text[:remaining])
        seen.add(text)
        total += len(prepared[-1])
    return prepared


async def attribute(
    *,
    user_input: str,
    answer: str,
    contexts: list[str],
    route_intent: str | None = None,
    route_reason: str | None = None,
) -> BadcaseResult | None:
    """判断一次低分回答的根因；判官不可用或判断为 none 时返回 None"""

    judge = _get_judge()
    if judge is None:
        return None

    payload = {
        "用户问题": user_input,
        "检索到的条款片段": _prepare_contexts(contexts),
        "系统回答": (answer or "")[:4000],
        "路由意图": route_intent,
        "路由理由": route_reason,
    }
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        judgement: BadcaseJudgement = await judge.ainvoke(
            [
                SystemMessage(SYSTEM_PROMPT),
                HumanMessage(json.dumps(payload, ensure_ascii=False)),
            ]
        )
    except Exception:
        logger.exception("Bad-case归因失败，已忽略")
        return None

    if judgement.reason == "none":
        return None
    return BadcaseResult(
        reason=judgement.reason,
        detail=judgement.detail[:MAX_DETAIL_CHARS],
        confidence=judgement.confidence,
    )


def upload(result: BadcaseResult, trace_id: str | None, client: Any | None = None) -> None:
    """把归因结果写回对应 trace：分类分数便于看板聚合，detail 放 comment"""

    if not trace_id:
        return
    try:
        client = client or get_langfuse_client()
        if client is None:
            return
        client.create_score(
            name=SCORE_REASON,
            value=result.reason,
            trace_id=trace_id,
            data_type="CATEGORICAL",
            comment=result.detail,
            metadata={
                "confidence": round(result.confidence, 3),
                "source": SCORE_COMMENT_SOURCE,
            },
        )
    except Exception:
        logger.warning("Bad-case归因分数上传失败", trace_id=trace_id)
