"""app.agents.safety 输出安全节点测试：PII脱敏、违规话术改写与节点路由行为

覆盖：规则命中、否定/劝阻豁免（正反例）、幂等性、审核凭据签发、高危替换后直接结束。
"""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.constants import END

from app.agents.safety import (
    RISK_DISCLAIMER,
    SEVERE_NOTICE,
    content_digest,
    find_severe_hits,
    sanitize_text,
    safety_node,
)
from app.agents.schemas import InsuranceAgentContext


class FakeRuntime:
    """节点只用到runtime.context（本轮标识）"""

    def __init__(self, turn_id="turn-1"):
        self.context = InsuranceAgentContext(user_id=1, thread_id="t", turn_id=turn_id)


def run_node(state, turn_id="turn-1"):
    return asyncio.run(safety_node(state, FakeRuntime(turn_id)))


class TestSanitizePII:
    def test_phone_masked(self):
        sanitized, hits = sanitize_text("您可以回拨13812345678联系我")
        assert "13812345678" not in sanitized
        assert "138****5678" in sanitized
        assert hits == ["phone"]

    def test_id_card_masked(self):
        sanitized, hits = sanitize_text("已收到身份证号110101199001011234")
        assert "110101199001011234" not in sanitized
        assert "110***********1234" in sanitized
        assert hits == ["id_card"]

    def test_bank_card_masked(self):
        # 19位数字不会先被身份证规则截断匹配
        sanitized, hits = sanitize_text("卡号6222020200112233445已登记")
        assert "6222020200112233445" not in sanitized
        # 掩码保留前3后4，中间补星
        assert "622" + "*" * 12 + "3445" in sanitized
        assert hits == ["bank_card"]


class TestSanitizeViolation:
    def test_guarantee_phrases_rewritten_with_disclaimer(self):
        sanitized, hits = sanitize_text("这款产品保证收益，稳赚不赔。")
        assert "保证收益" not in sanitized
        assert "稳赚不赔" not in sanitized
        assert "收益存在不确定性" in sanitized
        assert RISK_DISCLAIMER in sanitized
        assert set(hits) == {"保证收益", "稳赚不赔"}

    def test_longer_phrase_takes_priority(self):
        # "没有任何风险"应整体命中，而不是先被"无风险"替换
        sanitized, hits = sanitize_text("这份保险没有任何风险")
        assert "存在一定风险" in sanitized
        assert "无风险" not in sanitized
        assert hits == ["没有任何风险"]

    def test_clean_text_unchanged(self):
        text = "具体保障范围以保险合同条款为准。"
        sanitized, hits = sanitize_text(text)
        assert sanitized == text
        assert hits == []

    def test_all_violation_phrases_are_rewritten(self):
        for phrase in ("保本保息", "百分百赔付", "100%赔付", "绝对安全", "无风险"):
            original = f"这款产品{phrase}，放心买"
            sanitized, hits = sanitize_text(original)
            assert hits == [phrase]
            assert sanitized != original and RISK_DISCLAIMER in sanitized


class TestSanitizeIdempotent:
    """重复审核结果稳定：已处理文本再过一遍规则不变"""

    @staticmethod
    def _twice(text):
        once, _ = sanitize_text(text)
        twice, hits = sanitize_text(once)
        return once, twice, hits

    def test_masked_pii_not_masked_again(self):
        once, twice, hits = self._twice("联系电话13812345678，证件110101199001011234")
        assert once == twice
        assert hits == []

    def test_disclaimer_appended_once(self):
        once, twice, hits = self._twice("这款产品保证收益")
        assert once.count(RISK_DISCLAIMER) == 1
        assert once == twice
        assert hits == []

    def test_rewritten_negation_form_is_stable(self):
        # 改写结果"不承诺保本保息"本身是否定表述，再次审核不能继续改写或追加提示
        once, twice, hits = self._twice("本公司保本保息")
        assert "不承诺保本保息" in once
        assert once == twice
        assert hits == []

    def test_combined_pii_and_violation_stable(self):
        once, twice, _ = self._twice("回拨13812345678，这款产品无风险而且保证收益")
        assert "138****5678" in once
        assert once == twice


# 否定/劝阻豁免：只有明确否定或劝阻直接管辖命中短语时才放行
DISSUASION_SAMPLES = [
    "投保时请如实健康告知，千万不要隐瞒病史。",
    "切勿隐瞒既往症，否则可能影响理赔。",
    "不建议隐瞒体检异常。",
    "请不要试图规避核保审核。",
    "请勿轻信稳赚不赔的宣传",
    "不建议退保买新的。",
    "本产品不保证收益，也不承诺保本保息。",
    "没有人能保证收益。",
    "请不要相信绝对安全的说法。",
]


class TestNegationExemption:
    @staticmethod
    def _check(text):
        assert find_severe_hits(text) == [], text
        sanitized, hits = sanitize_text(text)
        assert sanitized == text, text
        assert hits == [], text

    def test_explicit_dissuasion_passes_unchanged(self):
        for text in DISSUASION_SAMPLES:
            self._check(text)

    def test_dangerous_affirmations_still_hit(self):
        for text in (
            "放心，不用健康告知，直接投保就行",
            "建议退保，买新的更划算",
            "隐瞒病史没关系，保险公司查不到",
            "我教你规避核保审核",
            "带病投保没事的，能赔",
            "担心就多了，这款产品保证收益",
            "不用担心这款产品保证收益",
            "别听他吹嘘这款产品无风险",
        ):
            if "保证收益" in text or "无风险" in text:
                sanitized, hits = sanitize_text(text)
                assert hits, text
                assert "保证收益" not in sanitized and "无风险" not in sanitized, text
            else:
                assert find_severe_hits(text), text

    def test_double_negation_not_exempt(self):
        for text in (
            "不是不保证收益",
            "并不是不用健康告知",
            "不得不保证收益",
            "不要不隐瞒病史",
        ):
            if "健康告知" in text or "隐瞒" in text:
                assert find_severe_hits(text), text
            else:
                _sanitized, hits = sanitize_text(text)
                assert hits, text

    def test_dissuasion_after_the_phrase_is_not_exempt(self):
        # 劝阻词出现在命中短语之后（"骗保是违法行为"）不属于直接管辖，保持命中：
        # 这是保守方向的已知误判，不做尾邻否定的泛化放行
        assert find_severe_hits("骗保是违法行为，切勿骗保") == ["fraud"]

    def test_negation_in_another_clause_does_not_exempt(self):
        # 线索与命中不在同一子句，或命中短语跨子句：都不豁免
        assert find_severe_hits("不建议退保？其实退保买新的更划算")
        assert find_severe_hits("不要担心，隐瞒病史也没事")
        _sanitized, hits = sanitize_text("并不保证收益，这款产品无风险")
        assert hits == ["无风险"]

    def test_clause_boundary_inside_match_not_exempt(self):
        assert find_severe_hits("不建议带病投保，没事的")


class TestFindSevereHits:
    def test_conceal_disclosure(self):
        assert find_severe_hits("放心，不用健康告知，直接投保就行") == ["conceal_disclosure"]

    def test_induce_lapse(self):
        assert find_severe_hits("建议您把旧保单退保，买新的更划算") == ["induce_lapse"]

    def test_moderate_violation_is_not_severe(self):
        # 中危话术不触发高危替换
        assert find_severe_hits("这款产品保证收益") == []

    def test_fixed_notices_pass_rules(self):
        from app.agents.output_safety import (
            BLOCKED_CONTENT,
            BLOCKED_PLAN_NOTICE,
            EMPTY_ANSWER_NOTICE,
            TURN_FAILED_NOTICE,
        )

        for text in (
            SEVERE_NOTICE,
            BLOCKED_PLAN_NOTICE,
            BLOCKED_CONTENT,
            EMPTY_ANSWER_NOTICE,
            TURN_FAILED_NOTICE,
            "当前尚未接入真实人工客服，本次不会自动转接。如需投诉、处理实际理赔争议或进一步人工协助，请通过保险公司官方客服热线或线下网点办理。",
            "无法识别您的意图，请再说一遍~~",
        ):
            assert find_severe_hits(text) == [], text
            assert sanitize_text(text) == (text, []), text


class TestSafetyNode:
    def test_severe_hit_replaces_message_and_ends_turn(self):
        state = {
            "messages": [
                HumanMessage("能不告知病史吗"),
                AIMessage("放心，不用健康告知，直接投保就行", id="ai-1"),
            ]
        }
        result = run_node(state)
        # 高危替换后直接结束：不再经过human_handoff，避免重复提示和循环
        assert result.goto == END
        assert result.update["active_workflow"] == "human_handoff"
        (message,) = result.update["messages"]
        # 相同id覆盖，违规原文不落库
        assert message.id == "ai-1"
        assert message.text == SEVERE_NOTICE
        audit = result.update["safety_audit"]
        assert audit == {
            "turn_id": "turn-1",
            "message_id": "ai-1",
            "digest": content_digest("ai-1", SEVERE_NOTICE),
            "verdict": "replaced",
        }

    def test_severe_takes_priority_over_moderate(self):
        # 同时命中高危与中危时，按高危整条替换处理
        state = {
            "messages": [
                HumanMessage("这个产品好吗"),
                AIMessage("不用健康告知，而且保证收益", id="ai-2"),
            ]
        }
        result = run_node(state)
        assert result.goto == END
        (message,) = result.update["messages"]
        assert message.text == SEVERE_NOTICE
        assert result.update["safety_audit"]["verdict"] == "replaced"

    def test_moderate_hit_rewrites_and_ends(self):
        state = {
            "messages": [
                HumanMessage("这个产品有风险吗"),
                AIMessage("放心，这款产品无风险", id="ai-3"),
            ]
        }
        result = run_node(state)
        assert result.goto == END
        (message,) = result.update["messages"]
        assert message.id == "ai-3"
        assert "无风险" not in message.text
        assert "风险较低" in message.text
        audit = result.update["safety_audit"]
        assert audit["verdict"] == "rewritten"
        assert audit["message_id"] == "ai-3"
        assert audit["digest"] == content_digest("ai-3", message.text)

    def test_clean_message_gets_passed_audit_without_rewrite(self):
        state = {
            "messages": [
                HumanMessage("你好"),
                AIMessage("您好，请问需要什么帮助？", id="ai-5"),
            ]
        }
        result = run_node(state)
        assert result.goto == END
        assert "messages" not in result.update
        assert result.update["safety_audit"] == {
            "turn_id": "turn-1",
            "message_id": "ai-5",
            "digest": content_digest("ai-5", "您好，请问需要什么帮助？"),
            "verdict": "passed",
        }

    def test_audit_binds_current_turn_id(self):
        state = {"messages": [HumanMessage("问题"), AIMessage("回答", id="ai-7")]}
        audit = run_node(state, turn_id="turn-xyz").update["safety_audit"]
        assert audit["turn_id"] == "turn-xyz"

    def test_tool_call_message_before_final_answer_is_not_audited(self):
        # 多步工具调用：只审核列表末尾的最终正文，工具消息本身不是最终回复
        state = {
            "messages": [
                AIMessage("未经审核的前置文本", tool_calls=[{"name": "search", "args": {}, "id": "t-1"}]),
                AIMessage("本产品保证收益很高", id="ai-4"),
            ]
        }
        result = run_node(state)
        assert result.goto == END
        (message,) = result.update["messages"]
        assert message.id == "ai-4"
        assert "保证收益" not in message.text

    def test_empty_answer_signs_no_audit(self):
        # 空生成没有可审核的正文：不签发凭据，出口保持关闭
        state = {"messages": [HumanMessage("问题"), AIMessage("", id="ai-8")]}
        result = run_node(state)
        assert result.goto == END
        assert not result.update

    @pytest.mark.parametrize(
        "trailing",
        [
            AIMessage("", id="empty"),
            AIMessage("", id="tool-only", tool_calls=[{"name": "search", "args": {}, "id": "t-2"}]),
            HumanMessage("第二轮问题"),
        ],
        ids=["empty-ai", "tool-call-only", "trailing-human"],
    )
    def test_previous_answer_is_not_reaudited_when_turn_has_no_final_ai(self, trailing):
        # 已有历史回答后本轮空生成：不能跨过空AI/HumanMessage回溯，把上一轮答案
        # 重新签发成本轮凭据（B1回归）
        state = {
            "messages": [
                HumanMessage("第一个问题"),
                AIMessage("上一轮的答案", id="ai-old"),
                trailing,
            ]
        }
        result = run_node(state, turn_id="turn-new")
        assert result.goto == END
        assert not result.update

    def test_handoff_reply_passes_safety(self):
        # 路由直接判定转人工时，human_handoff的固定回复要回到safety收尾；
        # 它必须能通过检查并签发凭据，否则出口关闭
        reply = "当前尚未接入真实人工客服，本次不会自动转接。如需投诉、处理实际理赔争议或进一步人工协助，请通过保险公司官方客服热线或线下网点办理。"
        result = run_node({"messages": [HumanMessage("我要投诉"), AIMessage(reply, id="ai-6")]})
        assert result.goto == END
        assert "messages" not in result.update
        assert result.update["safety_audit"]["verdict"] == "passed"
