from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

# 路由意图常量
Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "claim",
    "human_handoff",
    "fallback",
]


class RouteResult(BaseModel):
    """意图识别结果"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")


@dataclass(frozen=True)
class InsuranceAgentContext:
    """保险顾问Agent运行时上下文，由后端传入，不暴露给大模型"""

    user_id: int
    # 会话id：会话短期记忆（Redis缓存+摘要压缩）按它隔离
    thread_id: str | None = None
    # 本轮随机标识：由对话服务在每次调用前生成，安全节点把它写进审核凭据，
    # 服务层只认与本次 turn_id 一致的凭据，旧轮次的凭据不能冒充本轮结果
    turn_id: str | None = None


AdditionalInfo = dict[str, Any]


class SafetyAudit(TypedDict):
    """安全节点为「本轮最终回答」签发的审核凭据（每轮覆盖，只保留最近一轮）

    - turn_id：本轮随机标识，与旧历史严格区分
    - message_id / digest：被审核的消息ID与内容摘要，内容在审核后被改动即失效
    - verdict：passed（原文放行）/ rewritten（原位改写）/ replaced（高危整条替换）
    """

    turn_id: str | None
    message_id: str
    digest: str
    verdict: Literal["passed", "rewritten", "replaced"]


def merge_additional_info(
    left: dict[str, AdditionalInfo],
    right: dict[str, AdditionalInfo],
) -> dict[str, AdditionalInfo]:
    """按照AI消息id合并引用信息（不可变合并）"""
    if not left:
        return right
    return {**left, **right}


def merge_trace_ids(left: dict[str, str], right: dict[str, str]) -> dict[str, str]:
    """按照AI消息id合并消息→Langfuse trace映射（不可变合并）"""
    if not left:
        return right
    return {**left, **right}


class InsuranceAgentState(MessagesState):
    """保险顾问主Graph状态"""

    previous_workflow: Intent
    active_workflow: Intent
    # 路由判定理由：写入trace后，bad-case归因能区分"路由错了"还是"检索错了"
    route_reason: str
    # 记录AI回答中的引用来源信息，key为AI消息id
    additional_info: Annotated[
        dict[str, AdditionalInfo],
        merge_additional_info,
    ]
    # AI消息id → 本轮Langfuse trace_id，用户反馈接口据此把分数挂到对应trace
    trace_ids: Annotated[
        dict[str, str],
        merge_trace_ids,
    ]
    # 最近一轮最终回答的审核凭据；服务层只发送凭据校验通过的那条消息
    safety_audit: SafetyAudit