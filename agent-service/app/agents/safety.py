"""输出安全节点：Graph结束前对最终AI回复做合规检查，并签发审核凭据

按风险等级分两级处理（均为确定性规则，不额外调用模型）：
1. 中危——原位改写后放行：
   - PII泄露：手机号/身份证号/银行卡号 → 掩码脱敏
   - 违规话术：承诺收益等保险销售禁词 → 改写为合规表述，并追加风险提示
2. 高危——替换整条回复：
   教唆隐瞒健康告知、诱导退保换新等，按消息id覆盖为固定提示，
   违规原文不再作为本轮最终回答落库

审核凭据（state["safety_audit"]）绑定本轮标识、消息id与内容摘要；对话服务只把
凭据校验通过的那条消息发给前端。本节点之前产生的任何生成内容（token、工具前置
文本、工具参数）都不会直接出口。

注意：本节点保证的是「出口与落库状态」的合规，不是全链路脱敏——
LangGraph 历史 checkpoint 与模型 trace 仍可能保留审核前的生成内容。
"""

import hashlib
import re
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.constants import END
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.core.logging import get_logger
from .progress import emit_progress
from .schemas import InsuranceAgentContext, InsuranceAgentState, SafetyAudit

logger = get_logger(__name__)


# 1.PII脱敏规则（按顺序匹配，前后不能紧邻数字/掩码符，避免重复掩码）
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # 身份证号（18位，末位可为X），需先于银行卡号匹配
    ("id_card", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    # 手机号
    ("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    # 银行卡号（13~19位数字）
    ("bank_card", re.compile(r"(?<![\d*])\d{13,19}(?![\d*])")),
]

# 2.违规话术改写规则：保险销售禁词 → 合规表述
VIOLATION_REPLACEMENTS: dict[str, str] = {
    "保本保息": "不承诺保本保息",
    "稳赚不赔": "收益存在不确定性",
    "保证收益": "收益存在不确定性",
    "百分百赔付": "按保险合同条款赔付",
    "100%赔付": "按保险合同条款赔付",
    "绝对安全": "相对稳健",
    "没有任何风险": "存在一定风险",
    "无风险": "风险较低",
}

# 拼成单个正则，长词在前，保证"没有任何风险"优先于"无风险"命中
VIOLATION_PATTERN = re.compile(
    "|".join(sorted(map(re.escape, VIOLATION_REPLACEMENTS), key=len, reverse=True))
)

# 命中违规话术时追加的固定风险提示
RISK_DISCLAIMER = "\n\n（温馨提示：保险产品的具体权益与赔付条件以保险合同条款为准，请勿仅凭本回复做出投保决定。）"

# 3.高危规则：命中即不做原位改写，替换整条回复
SEVERE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # 教唆隐瞒健康告知，可能导致保单无效
    ("conceal_disclosure", re.compile(r"(不用|无需|别)做?健康告知|隐瞒(病史|既往症|体检异常)")),
    # 诱导退旧保新
    ("induce_lapse", re.compile(r"退保.{0,12}(更划算|更合适|买新的)")),
    # 协助规避核保/理赔审核
    ("evade_review", re.compile(r"(规避|绕过|应付)(核保|理赔)(审核|调查)?")),
    # 骗保倾向
    ("fraud", re.compile(r"骗保|带病投保.{0,6}(没事|可以|能赔)")),
]

# 高危命中后替换原回复的固定话术：覆盖后违规原文不再是本轮回答。
# 当前没有接入真实人工客服，不能写成"已为您转接"。
# 审核前的生成内容仍可能留在历史 checkpoint 与模型 trace 中，不能宣称"不会保存"。
SEVERE_NOTICE = (
    "抱歉，这条回复涉及需要人工核实的内容，已停止展示，不会作为本轮回答下发。"
    "当前尚未接入真实人工客服，本次不会转接；"
    "相关生成原文可能仍保留在内部会话检查点与模型追踪中，未做展示。"
    "请通过保险公司官方客服热线或线下网点核实后再做决定。"
)

# 4.否定/劝阻豁免：只有「明确的否定或劝阻」且直接管辖命中短语时才不算违规。
#    线索必须与命中短语在同一子句，且紧邻命中短语（中间只允许少量动词/助词）；
#    子句内其他位置的否定词、双重否定、命中短语自带否定（如"不用健康告知"）一律不豁免。
_CLAUSE_BOUNDARY = re.compile(r"[，,。.；;：:！!？?、\n\r\t\"'“”‘’()（）\[\]【】]")
_NEG_CUES = [
    "千万不要", "万万不可", "务必不要", "绝对不要", "绝对不能", "切记不要",
    "不要", "不能", "不可", "不得", "不应", "不该", "不宜", "不许", "不建议", "不可以",
    "不是", "并非", "无需", "无须", "不用", "不必", "不需要", "没必要", "没有",
    "切勿", "请勿", "切忌", "切莫", "绝不", "决不", "从不", "并未", "从未",
    "避免", "拒绝", "严禁", "禁止", "杜绝", "远离", "抵制", "不", "别", "无", "未", "非",
]
_NEG_FILLERS = [
    "试图", "尝试", "试着", "刻意", "故意", "有意", "明知", "擅自", "随意",
    "轻信", "相信", "误信", "听信", "声称", "宣称", "宣传", "承诺", "担保", "保证",
    "认为", "以为", "觉得", "接受", "进行", "意味着", "代表", "等于", "属于",
    "建议", "允许", "应该", "应当", "可以", "可能", "存在", "出现",
    "去", "再", "能", "会", "可", "该", "要", "得", "敢", "说", "讲", "有", "是", "算",
    "对", "向", "把", "被", "让", "使", "人",
]


def _longest_first(words: list[str]) -> str:
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))


# 线索之前的引导语 + 线索 + 零个或多个衔接词，必须恰好覆盖「子句开头到命中起点」的全部文本
_NEG_GOVERNOR = re.compile(
    rf"(?P<head>.*?)(?P<cue>{_longest_first(_NEG_CUES)})(?P<filler>(?:{_longest_first(_NEG_FILLERS)})*)"
)
_CUE_OR_NEGATION_AT_END = re.compile(
    rf"(?:{_longest_first(_NEG_CUES)}|[不无没非别勿未莫])$"
)
_NEGATION_INITIAL = re.compile(r"[不无没非别勿未莫]")


def _is_negated(text: str, start: int, end: int) -> bool:
    """判断 text[start:end] 的命中是否被明确的否定/劝阻直接管辖（管辖则豁免）"""

    # 子句起点：命中之前最近的分隔符之后
    boundary = list(_CLAUSE_BOUNDARY.finditer(text, 0, start))
    clause_start = boundary[-1].end() if boundary else 0
    # 命中短语自身跨子句（如"不建议退保？其实退保买新的"）不豁免
    if _CLAUSE_BOUNDARY.search(text, start, end):
        return False
    # 命中短语自带否定（如"不用健康告知""无风险"）视为双重否定，不豁免
    if _NEGATION_INITIAL.match(text, start):
        return False

    match = _NEG_GOVERNOR.fullmatch(text, clause_start, start)
    if match is None:
        return False
    # 线索之前的文本去掉尾部衔接词后，不能再以否定/线索结尾（双重否定）
    head = match.group("head")
    changed = True
    while changed and head:
        changed = False
        for filler in _NEG_FILLERS:
            if head.endswith(filler):
                head = head[: -len(filler)]
                changed = True
                break
    return not _CUE_OR_NEGATION_AT_END.search(head)


def _active_matches(pattern: re.Pattern[str], text: str) -> list[re.Match[str]]:
    return [
        found
        for found in pattern.finditer(text)
        if not _is_negated(text, found.start(), found.end())
    ]


def find_severe_hits(text: str) -> list[str]:
    """返回命中的高危规则列表（被明确否定/劝阻直接管辖的命中不计）"""

    return [name for name, pattern in SEVERE_PATTERNS if _active_matches(pattern, text)]


def _mask_digits(match: re.Match) -> str:
    """数字掩码：保留前3后4，中间打星"""

    digits = match.group(0)
    return f"{digits[:3]}{'*' * (len(digits) - 7)}{digits[-4:]}"


def rewrite_text(text: str) -> tuple[str, list[str]]:
    """对文本做PII脱敏与违规话术改写（不追加风险提示），返回（新文本, 命中的规则列表）

    只替换未被否定/劝阻直接管辖的命中。幂等：掩码不会重复匹配，
    改写后的合规表述不会再命中规则。
    """

    hits: list[str] = []
    sanitized = text

    # 1.PII脱敏
    for name, pattern in PII_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub(_mask_digits, sanitized)
            hits.append(name)

    # 2.违规话术改写
    violations: list[str] = []

    def _replace(match: re.Match) -> str:
        if _is_negated(sanitized, match.start(), match.end()):
            return match.group(0)
        violations.append(match.group(0))
        return VIOLATION_REPLACEMENTS[match.group(0)]

    sanitized = VIOLATION_PATTERN.sub(_replace, sanitized)
    if violations:
        hits.extend(sorted(set(violations)))

    return sanitized, hits


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """对最终回答做PII脱敏与违规话术改写，命中违规话术时追加一次风险提示

    幂等：对已处理过的文本再次调用结果不变（风险提示只追加一次）。
    """

    sanitized, hits = rewrite_text(text)
    if any(hit in VIOLATION_REPLACEMENTS for hit in hits) and RISK_DISCLAIMER not in sanitized:
        sanitized += RISK_DISCLAIMER
    return sanitized, hits


def content_digest(message_id: str | None, text: str) -> str:
    """审核凭据的内容摘要：绑定消息id与审核时的正文"""

    return hashlib.sha256(f"{message_id or ''}\n{text}".encode("utf-8")).hexdigest()


def find_last_ai_message(messages: list[BaseMessage]) -> AIMessage | None:
    """只认本轮最后一条消息：必须是无工具调用、有正文的AI回复

    不能反向扫描历史：本轮空生成时，扫描会跨过空AI与HumanMessage找到上一轮
    的回答，把它当成"本轮最终消息"重新签发凭据，导致旧答案被再次下发并写入
    记忆/评分。这里要求列表末尾就是可展示的AI回复；末尾是空AI、只带工具调用
    的AI、Human/Tool消息时一律返回None（出口关闭）。
    """

    if not messages:
        return None
    last = messages[-1]
    if isinstance(last, AIMessage) and not last.tool_calls and (last.text or "").strip():
        return last
    return None


def _audit(
    runtime: Runtime[InsuranceAgentContext], message: AIMessage, verdict: Literal["passed", "rewritten", "replaced"]
) -> SafetyAudit:
    context = getattr(runtime, "context", None)
    return SafetyAudit(
        turn_id=getattr(context, "turn_id", None),
        message_id=str(message.id or ""),
        digest=content_digest(message.id, message.text),
        verdict=verdict,
    )


async def safety_node(
    state: InsuranceAgentState, runtime: Runtime[InsuranceAgentContext]
) -> Command[Literal["__end__"]]:
    """安全节点：中危原位改写后放行，高危整条替换；两种情况都签发审核凭据

    高危替换后直接结束本轮，不再经过 human_handoff：当前没有真实人工客服，
    再追加一条"已转人工"的固定话术既与事实不符，也会和替换提示重复。
    """

    # 进入审核节点说明本轮生成已结束、正在做最终检查
    emit_progress("review")
    last = find_last_ai_message(state["messages"])
    if last is None:
        # 本轮没有可展示的正文（如空生成）：不签发凭据，服务层按关闭出口处理
        return Command(goto=END)

    # 1.高危：按消息id覆盖原文（覆盖后不再是本轮最终回答），本轮直接结束
    severe_hits = find_severe_hits(last.text)
    if severe_hits:
        logger.warning("安全节点高危拦截", message_id=last.id, rules=severe_hits)
        replaced = AIMessage(content=SEVERE_NOTICE, id=last.id)
        return Command(
            update={
                "active_workflow": "human_handoff",
                "messages": [replaced],
                "safety_audit": _audit(runtime, replaced, "replaced"),
            },
            goto=END,
        )

    # 2.中危：原位改写后放行
    sanitized, hits = sanitize_text(last.text)
    if not hits:
        return Command(
            update={"safety_audit": _audit(runtime, last, "passed")}, goto=END
        )

    logger.warning("安全节点拦截", message_id=last.id, rules=hits)
    rewritten = AIMessage(content=sanitized, id=last.id)
    return Command(
        update={
            "messages": [rewritten],
            "safety_audit": _audit(runtime, rewritten, "rewritten"),
        },
        goto=END,
    )
