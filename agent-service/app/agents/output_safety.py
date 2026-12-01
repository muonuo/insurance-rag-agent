"""输出安全辅助：审核凭据校验、载荷安全投影与固定安全提示

对话服务（实时 SSE）与历史读取（刷新页面）共用这一套投影，保证两处出口一致：
- 最终回答：只认安全节点签发、且与本轮标识/消息内容绑定的审核凭据
- additional_info / interrupt 载荷：只改写其中的用户可见字符串，
  产品ID、金额、action 等结构字段原样保留；高危的方案载荷不下发可操作卡片
"""

from collections.abc import Iterator
from typing import Any, Literal, NamedTuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from .safety import (
    SEVERE_NOTICE,
    content_digest,
    find_last_ai_message,
    find_severe_hits,
    rewrite_text,
    sanitize_text,
)
from .schemas import SafetyAudit

# 以下均为固定提示（非模型生成），用于关闭出口的各种情况，不伪装成成功回答
EMPTY_ANSWER_NOTICE = "本轮没有生成可展示的回复，请稍后重新发送消息。"
# 失败提示不承诺"同一请求立即重试"：图已经跑过的失败可能已产生工具副作用，
# 幂等键会被保留，用户需要重新发送消息而不是重复提交同一个 client_message_id。
TURN_FAILED_NOTICE = (
    "本轮回复未能完成安全审核，为保护您的内容安全，本次不展示任何回复内容。"
    "请稍后重新发送消息。"
)
# 载荷里某个字符串未通过审核时，只替换这一段，结构保持不变
BLOCKED_CONTENT = "（该内容未通过安全审核，已隐藏）"
# 方案确认卡片整体未通过审核：不展示可操作卡片
BLOCKED_PLAN_NOTICE = (
    "这份推荐方案未通过安全审核，已停止展示，不会保存为正式方案。"
    "当前尚未接入真实人工客服，本次不会转接；"
    "相关原文可能仍保留在内部会话检查点与模型追踪中，未做展示。"
    "请通过保险公司官方客服热线或线下网点核实后再做决定。"
)

# 结构字段：标识、金额、动作等取值不做文本改写（脱敏规则会破坏长数字形式的单号）
STRUCTURAL_KEYS = frozenset(
    {
        "id",
        "product_id",
        "plan_id",
        "item_id",
        "policy_id",
        "source_id",
        "action",
        "actions",
        "status",
        "priority",
        "policy_number",
        "application_no",
        "insured_id_no_masked",
        "annual_premium_budget",
        "min_premium",
        "max_premium",
        "coverage_amount",
        "premium_amount",
    }
)

_VERDICTS = ("passed", "rewritten", "replaced")


class ReviewedAnswer(NamedTuple):
    message_id: str
    text: str
    verdict: str


def verify_reviewed_answer(values: dict[str, Any], turn_id: str | None) -> ReviewedAnswer | None:
    """校验本轮审核凭据并返回可发送的最终回答；任何不一致都返回None（关闭出口）

    凭据必须同时满足：本轮标识一致、消息id是状态里最后一条可展示AI消息、
    内容摘要与审核时一致、verdict合法。旧轮次的凭据、旧id配新内容、审核后被
    改动的消息都无法通过。
    """

    try:
        if not turn_id:
            return None
        audit = values.get("safety_audit")
        if not isinstance(audit, dict) or audit.get("turn_id") != turn_id:
            return None
        message_id = audit.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            return None
        if audit.get("verdict") not in _VERDICTS:
            return None

        messages = values.get("messages") or []
        last = find_last_ai_message([m for m in messages if isinstance(m, BaseMessage)])
        if last is None or str(last.id or "") != message_id:
            return None
        text = last.text
        if not isinstance(text, str) or not text.strip():
            return None
        if content_digest(last.id, text) != audit.get("digest"):
            return None
        # 纵深防御：放行前再过一遍规则，高危或仍需改写说明凭据与内容对不上
        if find_severe_hits(text) or sanitize_text(text)[0] != text:
            return None
        return ReviewedAnswer(message_id, text, audit["verdict"])
    except Exception:
        return None


def is_empty_turn(values: dict[str, Any]) -> bool:
    """本轮是否确实没有可展示的AI正文（空生成/没有新增AI消息）

    只看本轮末尾：末尾是空正文AI，或者图没有追加AI消息、最后一条是用户输入，
    都算空回复。末尾是上一轮留下的非空AI（如无挂起中断的空 resume）不算空，
    这类情况应归为凭据失效，不能伪装成"本轮没有生成"。
    """

    messages = values.get("messages") or []
    if not isinstance(messages, (list, tuple)):
        # 结构异常按"有正文但无法确认"处理，由调用方关闭出口
        return False
    if not messages:
        return True
    last = messages[-1]
    if isinstance(last, AIMessage):
        return not last.tool_calls and not (last.text or "").strip()
    return isinstance(last, HumanMessage)


def resolve_turn_answer(
    values: dict[str, Any], turn_id: str | None
) -> tuple[ReviewedAnswer | None, Literal["ok", "empty", "invalid"]]:
    """把本轮状态归类为：已审核可发送 / 空生成 / 凭据失效

    凭据失效（哈希不符、旧轮次凭据、消息被改动等）不能当成空回复静默放行：
    只要本轮签发过凭据却校验失败，或末尾留着上一轮的非空回答，都必须关闭出口
    并按失败处理。
    """

    reviewed = verify_reviewed_answer(values, turn_id)
    if reviewed is not None:
        return reviewed, "ok"

    audit = values.get("safety_audit")
    if isinstance(audit, dict) and audit.get("turn_id") == turn_id:
        # 本轮确实签发过凭据，但内容/id/摘要校验失败
        return None, "invalid"
    if is_empty_turn(values):
        return None, "empty"
    return None, "invalid"


def interrupt_value(item: Any) -> Any:
    """Interrupt对象取其value；兼容直接是dict的情况"""

    return getattr(item, "value", item)


def visible_strings(value: Any, *, key: str | None = None) -> Iterator[str]:
    """遍历载荷中用户可见的字符串（跳过结构字段的取值）"""

    if isinstance(value, str):
        if key not in STRUCTURAL_KEYS:
            yield value
    elif isinstance(value, dict):
        for name, item in value.items():
            if isinstance(name, str):
                yield name
            yield from visible_strings(item, key=name if isinstance(name, str) else None)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from visible_strings(item)


def project_payload(value: Any, *, key: str | None = None) -> Any:
    """载荷的安全投影：字符串脱敏/改写（高危整段替换为占位提示），结构不变

    载荷里的字符串是卡片/引用的短文本，只做脱敏与改写，不追加风险提示。
    """

    if isinstance(value, str):
        if key in STRUCTURAL_KEYS:
            return value
        if find_severe_hits(value):
            return BLOCKED_CONTENT
        return rewrite_text(value)[0]
    if isinstance(value, dict):
        projected: dict[Any, Any] = {}
        for index, (name, item) in enumerate(value.items()):
            if isinstance(name, str):
                # 键名同样可能被模型写入可见文本：只做脱敏/改写
                new_name, _hits = rewrite_text(name)
                if find_severe_hits(name) or (new_name != name and new_name in value):
                    new_name = f"已隐藏字段{index}"
            else:
                new_name = name
            projected[new_name] = project_payload(item, key=name if isinstance(name, str) else None)
        return projected
    if isinstance(value, (list, tuple)):
        return [project_payload(item) for item in value]
    return value


def project_interrupt(value: Any) -> tuple[dict[str, Any] | None, bool]:
    """方案确认卡片的安全投影，返回（可下发的载荷, 是否因高危被拦截）

    高危载荷返回(None, True)：不能改写后仍让用户确认原方案，也不下发可操作卡片。
    """

    if not isinstance(value, dict):
        return None, False
    if any(find_severe_hits(text) for text in visible_strings(value)):
        return None, True
    payload = project_payload(value)
    return (payload if isinstance(payload, dict) else None), False


def project_history_text(text: str) -> str:
    """历史assistant正文的安全投影：高危整条替换，其余脱敏/改写

    历史里只有最近一轮有审核凭据，更早的消息以及中断前未经安全节点的文本
    都在这里再做一次投影；已审核过的文本重复投影结果不变（幂等）。
    """

    if find_severe_hits(text):
        return SEVERE_NOTICE
    return sanitize_text(text)[0]
