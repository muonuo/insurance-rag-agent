"""对话服务输出安全：真实 LangGraph 小图 + 假模型 + InMemorySaver 的定向测试

验证出口规则：审核前不发送任何生成内容；只发送本轮一条经安全节点审核的最终回答；
审核凭据绑定本轮与内容；出错关闭出口；引用与确认卡片先做安全投影；
历史读取做同样的投影。小图复用生产的安全节点与状态结构，拓扑与生产一致；
最后一组用例直接构建生产主Graph（假模型，隔离真实Milvus/数据库/Redis/Langfuse）。
"""

import asyncio
import importlib
import json
import sys
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.constants import START
from langgraph.store.memory import InMemoryStore
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

import app.modules.chat.service as chat_service_module
from app.agents.output_safety import (
    BLOCKED_PLAN_NOTICE,
    EMPTY_ANSWER_NOTICE,
    TURN_FAILED_NOTICE,
    is_empty_turn,
    resolve_turn_answer,
    verify_reviewed_answer,
)
from app.core.idempotency import ACQUIRED, TurnLease
from app.agents.progress import emit_progress
from app.agents.safety import RISK_DISCLAIMER, SEVERE_NOTICE, content_digest, safety_node
from app.agents.schemas import (
    InsuranceAgentContext,
    InsuranceAgentState,
    RouteResult,
)
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService
from app.modules.chat_thread.service import ChatThreadService

# 与 orchestrator.human_handoff_node 相同的固定话术
HANDOFF_REPLY = (
    "当前尚未接入真实人工客服，本次不会自动转接。"
    "如需投诉、处理实际理赔争议或进一步人工协助，"
    "请通过保险公司官方客服热线或线下网点办理。"
)
FIXED_GREETING = "您好，我是您的保险顾问，可以帮您咨询产品、推荐方案或办理理赔。"
GREETING_TAG = "固定问候"
HANDOFF_TAG = "转人工"
RAW_PHONE = "13812345678"
MASKED_PHONE = "138****5678"
FORCED_REJECTION = {"action": "reject", "reject_reason": "方案未通过安全审核，已自动取消保存"}
RISK_DISCLAIMER_TEXT = "{}" + RISK_DISCLAIMER
HIGH_RISK_REASON = "无需健康告知即可投保"


class ScriptedFakeModel(BaseChatModel):
    """假模型：每次调用消费一条脚本；文本按 chunk_size 切成增量，模拟跨token边界的流式输出"""

    script: list[Any] = []
    index: int = 0
    chunk_size: int = 1

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _message(self) -> AIMessage:
        item = self.script[self.index] if self.index < len(self.script) else "（脚本已用完）"
        self.index += 1
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, tuple):
            _kind, text, name, args = item
            return AIMessage(
                content=text,
                tool_calls=[
                    {"name": name, "args": args, "id": f"call-{self.index}", "type": "tool_call"}
                ],
            )
        return AIMessage(content=str(item))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._message())])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        message = self._message()
        text = str(message.content or "")
        for start in range(0, len(text), self.chunk_size):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=text[start : start + self.chunk_size], id=message.id
                )
            )
        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_calls=message.tool_calls, id=message.id)
            )
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", id=message.id, chunk_position="last")
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for chunk in self._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
            yield chunk


def text_and_tool(text, name, args):
    """脚本项：一条同时带前置文本和工具调用的AI消息"""
    return ("text+tool", text, name, args)


SAVED_DECISIONS: list[dict] = []


@tool
def lookup_clause(q: str) -> str:
    """查询保险条款"""
    sources = {
        "ref-001": {
            "product_id": 1,
            "clause_name": "测试医疗险条款",
            "content": f"等待期相关条款：{q}。咨询电话13812345678",
        }
    }
    get_stream_writer()({"type": "additional_info", "data": sources})
    return json.dumps(sources, ensure_ascii=False)


@tool
def save_plan(reason: str) -> str:
    """保存推荐方案"""
    decision = interrupt(
        {
            "plan": {
                "plan_name": "家庭保障方案",
                "summary": reason,
                "items": [
                    {
                        "product_id": 7,
                        "product_name": "测试医疗险",
                        "annual_premium_budget": "3000.00",
                        "recommendation_reason": reason,
                    }
                ],
            },
            "confirm_info": "是否确认保存这份保险推荐方案？",
            "action": ["approve", "reject"],
        }
    )
    SAVED_DECISIONS.append(decision)
    return "已保存" if decision.get("action") == "approve" else "已取消保存"


def build_graph(model) -> Any:
    """与生产拓扑一致的小图：route → 子Agent / handoff → safety(生产节点) → END"""

    async def route_node(state: InsuranceAgentState, runtime: Runtime[InsuranceAgentContext]):
        question = state["messages"][-1].text
        if question == GREETING_TAG:
            return Command(
                update={"active_workflow": "chitchat", "messages": [AIMessage(FIXED_GREETING)]},
                goto="safety",
            )
        if question == HANDOFF_TAG:
            return Command(update={"active_workflow": "human_handoff"}, goto="human_handoff")
        return Command(update={"active_workflow": "recommendation_plan"}, goto="advisor")

    def human_handoff_node(state: InsuranceAgentState):
        return {"messages": [AIMessage(HANDOFF_REPLY)]}

    builder = StateGraph(InsuranceAgentState, context_schema=InsuranceAgentContext)
    builder.add_node("route", route_node)
    builder.add_node(
        "advisor",
        create_agent(
            model,
            tools=[lookup_clause, save_plan],
            checkpointer=True,
            context_schema=InsuranceAgentContext,
            system_prompt="测试用子Agent",
        ),
    )
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("safety", safety_node)
    builder.add_edge(START, "route")
    builder.add_edge("advisor", "safety")
    builder.add_edge("human_handoff", "safety")
    return builder.compile(checkpointer=InMemorySaver())


class FakeRepository:
    async def required_owner(self, user_id, thread_id):
        return SimpleNamespace(id=thread_id, user_id=user_id)


class FakeTraceHandler(BaseCallbackHandler):
    """占位追踪handler：只提供last_trace_id，不上报任何数据"""

    def __init__(self, trace_id):
        self.last_trace_id = trace_id


class Recorder:
    def __init__(self):
        self.memory: list[tuple[str, str, str]] = []
        self.eval_calls: list[dict] = []

    async def append_turn(self, thread_id, user_text, answer_text):
        self.memory.append((thread_id, user_text, answer_text))

    def schedule(self, **kwargs):
        self.eval_calls.append(kwargs)


@pytest.fixture(autouse=True)
def isolated_outlets(monkeypatch):
    """隔离真实 Langfuse 与 Redis：默认无追踪；用例可再覆盖 handler"""

    SAVED_DECISIONS.clear()
    ROUTES_TAKEN.clear()
    recorder = Recorder()
    monkeypatch.setattr(chat_service_module, "create_langfuse_handler", lambda: None)
    monkeypatch.setattr(chat_service_module, "maybe_schedule_eval", recorder.schedule)
    monkeypatch.setattr(chat_service_module.session_memory, "append_turn", recorder.append_turn)
    return recorder


def make_service(*script, handler=None, monkeypatch=None):
    graph = build_graph(ScriptedFakeModel(script=list(script)))
    service = ChatService(session=None, agent=graph)
    service.repository = FakeRepository()
    if handler is not None:
        monkeypatch.setattr(
            chat_service_module, "create_langfuse_handler", lambda: handler
        )
    return service, graph


def turn(service, thread_id, message=None, decision=None):
    request = ChatRequest(thread_id=thread_id, message=message, decision=decision)

    async def run():
        return [event async for event in service.chat_stream(1, request)]

    return asyncio.run(run())


def message_texts(events):
    return [event.data for event in events if event.event == "message"]


def event_kinds(events, *, include_progress=False):
    # 既有断言检查业务事件顺序；进度用例显式检查完整序列。
    return [event.event for event in events if include_progress or event.event != "progress"]


def all_text(events):
    return json.dumps([event.data for event in events], ensure_ascii=False, default=str)


def snapshot(graph, thread_id):
    return asyncio.run(
        graph.aget_state({"configurable": {"thread_id": str(thread_id)}})
    )


def final_ai(values):
    return [m for m in values["messages"] if isinstance(m, AIMessage) and m.text][-1]


def make_history_service(graph):
    service = ChatThreadService(session=None, agent=graph)
    service.repository = FakeRepository()
    return service


class TestSendOnlyReviewedAnswer:
    def test_sensitive_text_across_token_boundaries_is_reviewed_before_send(self):
        # 手机号与违规话术都跨多个增量；收集全部SSE后不得出现原始敏感串
        service, _ = make_service(f"这款产品保证收益，请回拨{RAW_PHONE}咨询")
        events = turn(service, uuid4(), message="这个产品怎么样")

        assert event_kinds(events) == ["message", "done"]
        (text,) = message_texts(events)
        assert RAW_PHONE not in text and "保证收益" not in text
        assert MASKED_PHONE in text and "收益存在不确定性" in text
        assert RAW_PHONE not in all_text(events)

    def test_high_risk_text_is_replaced_and_never_streamed(self):
        raw = "放心，不用健康告知，直接投保就行"
        service, _ = make_service(raw)
        events = turn(service, uuid4(), message="能不告知病史吗")

        assert event_kinds(events) == ["message", "done"]
        assert message_texts(events) == [SEVERE_NOTICE]
        assert "不用健康告知" not in all_text(events)
        # 替换提示如实说明没有真实人工客服
        assert "尚未接入真实人工客服" in SEVERE_NOTICE and "已为您转接" not in SEVERE_NOTICE

    def test_tool_preamble_and_tool_args_are_not_leaked(self):
        preamble = "我先查一下条款，这款保证收益哦"
        service, graph = make_service(
            text_and_tool(preamble, "lookup_clause", {"q": "等待期"}),
            "等待期为180天。[ref-001]",
        )
        thread_id = uuid4()
        events = turn(service, thread_id, message="等待期多久")

        assert message_texts(events) == ["等待期为180天。[ref-001]"]
        assert "保证收益哦" not in all_text(events) and preamble not in all_text(events)
        # 引用先做安全投影：条款内容里的手机号被掩码
        refs = [event.data for event in events if event.event == "additional_info"]
        assert refs == [
            {
                "ref-001": {
                    "product_id": 1,
                    "clause_name": "测试医疗险条款",
                    "content": f"等待期相关条款：等待期。咨询电话{MASKED_PHONE}",
                }
            }
        ]
        # 落库的引用与实时下发一致，并按本轮消息id关联
        values = snapshot(graph, thread_id).values
        assert values["additional_info"] == {final_ai(values).id: refs[0]}

    def test_clean_answer_sent_once(self):
        service, _ = make_service("这款产品的等待期为180天。[ref-001]")
        events = turn(service, uuid4(), message="等待期多久")
        assert message_texts(events) == ["这款产品的等待期为180天。[ref-001]"]
        assert event_kinds(events) == ["message", "done"]


class TestProtocolCompatibility:
    def test_fixed_reply_from_route_is_sent_once_with_meta(self, monkeypatch):
        service, graph = make_service(
            handler=FakeTraceHandler("trace-fixed"), monkeypatch=monkeypatch
        )
        thread_id = uuid4()
        events = turn(service, thread_id, message=GREETING_TAG)

        assert message_texts(events) == [FIXED_GREETING]
        values = snapshot(graph, thread_id).values
        assert event_kinds(events) == ["message", "meta", "done"]
        assert [e.data for e in events if e.event == "meta"] == [
            {"message_id": final_ai(values).id}
        ]
        assert values["trace_ids"] == {final_ai(values).id: "trace-fixed"}

    def test_handoff_reply_states_no_real_agent(self):
        service, _ = make_service()
        events = turn(service, uuid4(), message=HANDOFF_TAG)
        assert message_texts(events) == [HANDOFF_REPLY]
        assert "尚未接入真实人工客服" in HANDOFF_REPLY
        assert "已转人工" not in HANDOFF_REPLY and "请稍候" not in HANDOFF_REPLY
        # 固定话术工作流不开放反馈
        assert event_kinds(events) == ["message", "done"]

    def test_interrupt_turn_sends_card_and_no_answer_text(self):
        service, _ = make_service(
            text_and_tool("为您整理了方案：", "save_plan", {"reason": "适合有医保的家庭"}),
            "方案已保存",
        )
        events = turn(service, uuid4(), message="推荐方案")

        # 中断前模型生成的引导文字不出口，本轮没有message事件
        assert message_texts(events) == []
        assert "为您整理了方案" not in all_text(events)
        assert event_kinds(events) == ["interrupt", "done"]
        payload = events[0].data
        assert payload["confirm_info"] == "是否确认保存这份保险推荐方案？"
        assert payload["action"] == ["approve", "reject"]
        assert payload["plan"]["items"][0]["product_id"] == 7

    def test_resume_sends_reviewed_final_answer(self):
        service, _ = make_service(
            text_and_tool("为您整理了方案：", "save_plan", {"reason": "适合有医保的家庭"}),
            "方案已保存，这款产品保证收益",
        )
        thread_id = uuid4()
        turn(service, thread_id, message="推荐方案")

        events = turn(service, thread_id, decision={"action": "approve"})

        assert message_texts(events) == ["方案已保存，这款产品收益存在不确定性" + RISK_DISCLAIMER]
        assert event_kinds(events)[-1] == "done"
        assert SAVED_DECISIONS == [{"action": "approve"}]

    def test_card_strings_are_sanitized_but_structure_kept(self):
        service, _ = make_service(
            text_and_tool("方案如下", "save_plan", {"reason": f"保证收益，联系{RAW_PHONE}"})
        )
        events = turn(service, uuid4(), message="推荐方案")

        assert event_kinds(events) == ["interrupt", "done"]
        payload = events[0].data
        assert RAW_PHONE not in all_text(events) and "保证收益" not in all_text(events)
        item = payload["plan"]["items"][0]
        assert payload["action"] == ["approve", "reject"]
        assert item["product_id"] == 7
        assert item["annual_premium_budget"] == "3000.00"
        assert item["recommendation_reason"] == f"收益存在不确定性，联系{MASKED_PHONE}"


class TestConsistency:
    def test_rewritten_answer_drives_display_state_and_meta(self, monkeypatch):
        service, graph = make_service(
            "这款产品保证收益",
            handler=FakeTraceHandler("trace-1"),
            monkeypatch=monkeypatch,
        )
        thread_id = uuid4()
        events = turn(service, thread_id, message="值得买吗")

        (text,) = message_texts(events)
        values = snapshot(graph, thread_id).values
        message = final_ai(values)
        assert message.text == text
        assert "保证收益" not in text
        assert values["safety_audit"]["verdict"] == "rewritten"
        assert values["trace_ids"] == {message.id: "trace-1"}
        assert [e.data for e in events if e.event == "meta"] == [{"message_id": message.id}]

    def test_memory_and_eval_use_reviewed_answer(self, isolated_outlets, monkeypatch):
        service, _ = make_service(
            "这款产品保证收益", handler=FakeTraceHandler("trace-1"), monkeypatch=monkeypatch
        )
        turn(service, uuid4(), message="值得买吗")

        assert len(isolated_outlets.memory) == 1
        _thread, user_text, answer = isolated_outlets.memory[0]
        assert user_text == "值得买吗"
        assert "保证收益" not in answer and "收益存在不确定性" in answer
        assert len(isolated_outlets.eval_calls) == 1
        assert isolated_outlets.eval_calls[0]["answer"] == answer
        assert isolated_outlets.eval_calls[0]["trace_id"] == "trace-1"
        assert isolated_outlets.eval_calls[0]["has_interrupt"] is False

    def test_no_langfuse_still_enforced_and_no_meta(self, isolated_outlets):
        service, _ = make_service("这款产品保证收益")
        events = turn(service, uuid4(), message="值得买吗")
        assert "保证收益" not in all_text(events)
        assert "meta" not in event_kinds(events)
        assert len(isolated_outlets.eval_calls) == 1
        assert isolated_outlets.eval_calls[0]["trace_id"] is None

    def test_replaced_turn_skips_memory_and_eval(self, isolated_outlets):
        service, _ = make_service("放心，不用健康告知，直接投保就行")
        turn(service, uuid4(), message="能不告知吗")
        assert isolated_outlets.memory == []
        assert isolated_outlets.eval_calls == []

    def test_stale_audit_is_not_replayed_on_empty_resume(self, isolated_outlets):
        service, _ = make_service("上一轮的回答")
        thread_id = uuid4()
        first = turn(service, thread_id, message="第一个问题")
        assert message_texts(first) == ["上一轮的回答"]
        isolated_outlets.memory.clear()

        # 没有待处理中断的空resume：上一轮的审核凭据属于旧轮次，不能当成本轮结果。
        # 状态里仍留着上一轮的非空回答，属于凭据失效，不能伪装成"本轮没有生成"
        events = turn(service, thread_id, decision={"action": "approve"})

        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert "上一轮的回答" not in all_text(events)
        assert isolated_outlets.memory == []

    def test_empty_second_turn_does_not_replay_previous_answer(self, isolated_outlets):
        # B1回归：同thread先正常回答、再空生成。安全节点不能跨过空AI回溯，
        # 把上一轮答案重新签发为本轮凭据后再次下发/写记忆
        service, graph = make_service("上一轮的回答", "")
        thread_id = uuid4()
        first = turn(service, thread_id, message="第一个问题")
        assert message_texts(first) == ["上一轮的回答"]
        audit_before = snapshot(graph, thread_id).values["safety_audit"]
        isolated_outlets.memory.clear()
        isolated_outlets.eval_calls.clear()

        events = turn(service, thread_id, message="第二个问题（空生成）")

        assert message_texts(events) == [EMPTY_ANSWER_NOTICE]
        assert "上一轮的回答" not in all_text(events)
        # 本轮没有生成正文：旧凭据没有被重新签发成本轮凭据
        assert snapshot(graph, thread_id).values["safety_audit"] == audit_before
        assert isolated_outlets.memory == [] and isolated_outlets.eval_calls == []


class FakeAuditedAgent:
    """直接伪造checkpoint状态：验证凭据校验本身（真实图见其余用例）"""

    def __init__(self, values_factory):
        self.values_factory = values_factory
        self.contexts: list[Any] = []
        self.stream = FakeStream()

    async def astream_events(self, graph_input, config, *, context, **kwargs):
        self.contexts.append(context)
        return self.stream

    async def aget_state(self, config):
        values = self.values_factory(self.contexts[-1].turn_id) if self.contexts else {}
        return SimpleNamespace(values=values, interrupts=None, tasks=())

    async def aupdate_state(self, config, value):
        pass


class FakeStream:
    def __init__(self, interrupts=None):
        self._interrupts = interrupts or []
        self.aborted = False

    async def __aiter__(self):
        for item in ():
            yield item

    async def interrupts(self):
        return self._interrupts

    async def abort(self):
        self.aborted = True


def service_with(agent):
    service = ChatService(session=None, agent=agent)
    service.repository = FakeRepository()
    return service


def audited_values(answer, turn_id, *, message_id="m1", verdict="passed", digest=None, workflow="claim"):
    return {
        "active_workflow": workflow,
        "messages": [HumanMessage("问题"), AIMessage(answer, id=message_id)],
        "safety_audit": {
            "turn_id": turn_id,
            "message_id": message_id,
            "digest": digest or content_digest(message_id, answer),
            "verdict": verdict,
        },
    }


class TestAuditCredential:
    RAW = "这款产品保证收益，回拨13812345678"

    def test_valid_credential_returns_reviewed_text(self):
        values = audited_values("已审核的回答", "turn-9")
        reviewed = verify_reviewed_answer(values, "turn-9")
        assert reviewed is not None and reviewed.text == "已审核的回答"
        assert reviewed.verdict == "passed"

    @pytest.mark.parametrize(
        "values, turn_id",
        [
            ({}, "turn-9"),
            ({"messages": [AIMessage("旧回答", id="m1")]}, "turn-9"),
            (audited_values("旧回答", "old-turn"), "turn-9"),  # 旧轮次凭据
            (audited_values("回答", "turn-9", digest="0" * 64), "turn-9"),  # 内容被改
            (audited_values("回答", "turn-9", verdict="unknown"), "turn-9"),
            (audited_values("回答", None), "turn-9"),
            (audited_values("回答", "turn-9", message_id=""), "turn-9"),
            ({"safety_audit": "not-a-dict", "messages": []}, "turn-9"),
            ({"safety_audit": None, "messages": None}, "turn-9"),
        ],
    )
    def test_invalid_credential_fails_closed(self, values, turn_id):
        assert verify_reviewed_answer(values, turn_id) is None

    def test_missing_turn_id_fails_closed(self):
        assert verify_reviewed_answer(audited_values("回答", "turn-9"), None) is None

    def test_empty_turn_and_invalid_credential_are_distinguished(self):
        # 空生成：末尾是空AI，安全节点没有签发凭据
        empty = {"messages": [HumanMessage("问题"), AIMessage("", id="m-empty")]}
        assert is_empty_turn(empty) is True
        assert resolve_turn_answer(empty, "turn-9") == (None, "empty")

        # 凭据失效：末尾留着别的轮次/被改动的非空回答，不能当空回复放行
        stale = {
            "messages": [HumanMessage("问题"), AIMessage("旧回答", id="m-old")],
            "safety_audit": {
                "turn_id": "old-turn",
                "message_id": "m-old",
                "digest": content_digest("m-old", "旧回答"),
                "verdict": "passed",
            },
        }
        assert is_empty_turn(stale) is False
        assert resolve_turn_answer(stale, "turn-9") == (None, "invalid")

    def test_audited_message_must_be_the_last_displayable_answer(self):
        values = audited_values("被审核的回答", "turn-9")
        values["messages"].append(AIMessage("审核后又追加的回答", id="m2"))
        assert verify_reviewed_answer(values, "turn-9") is None

    def test_forged_credential_cannot_pass_raw_text(self):
        # 凭据摘要与内容对得上，但内容本身仍是高危/需改写：纵深防御再拦一次
        assert verify_reviewed_answer(audited_values(self.RAW, "turn-9"), "turn-9") is None
        assert (
            verify_reviewed_answer(
                audited_values("放心，不用健康告知，直接投保就行", "turn-9"), "turn-9"
            )
            is None
        )

    def test_service_sends_nothing_when_content_changed_after_audit(self, isolated_outlets):
        raw = "审核后被改动的原文，含手机号13812345678"
        agent = FakeAuditedAgent(lambda turn_id: audited_values(raw, turn_id, digest=content_digest("m1", "审核时的内容")))

        events = turn(service_with(agent), uuid4(), message="问题")

        # 本轮签发过凭据但内容被改：按审核失败关闭出口，不能归类为空回复
        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert "13812345678" not in all_text(events)
        assert isolated_outlets.memory == []

    def test_service_sends_nothing_for_foreign_turn_credential(self, isolated_outlets):
        agent = FakeAuditedAgent(lambda turn_id: audited_values("别的轮次的回答", "old-turn"))

        events = turn(service_with(agent), uuid4(), message="问题")

        # 状态末尾是别的轮次的非空回答，没有本轮凭据：属于凭据失效，不是空回复
        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert "别的轮次的回答" not in all_text(events)

    def test_service_passes_turn_id_in_runtime_context(self):
        agent = FakeAuditedAgent(lambda turn_id: audited_values("已审核的回答", turn_id))
        turn(service_with(agent), uuid4(), message="问题")
        turn_id = agent.contexts[0].turn_id
        assert isinstance(turn_id, str) and len(turn_id) == 32


class TestFailClosed:
    def test_generation_error_yields_fixed_notice_only(self):
        secret = "api_key=sk-secret tool_args={phone: 13812345678}"
        service, _ = make_service(RuntimeError(secret))
        events = turn(service, uuid4(), message="会出错的轮")

        assert event_kinds(events) == ["message", "done"]
        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert "sk-secret" not in all_text(events)
        assert "RuntimeError" not in all_text(events)

    def test_empty_generation_yields_notice(self):
        service, _ = make_service("")
        events = turn(service, uuid4(), message="空回答")
        assert message_texts(events) == [EMPTY_ANSWER_NOTICE]
        assert event_kinds(events) == ["message", "done"]

    def test_state_read_error_fails_closed(self, monkeypatch):
        graph = build_graph(ScriptedFakeModel(script=["任意回答"]))
        service = ChatService(session=None, agent=graph)
        service.repository = FakeRepository()
        calls = {"n": 0}

        async def flaky_aget_state(config):
            calls["n"] += 1
            if calls["n"] > 1:  # 第一次是轮前读挂起中断，第二次是读最终状态
                raise RuntimeError("state store down: 任意回答")
            return SimpleNamespace(values={}, interrupts=None, tasks=())

        monkeypatch.setattr(graph, "aget_state", flaky_aget_state)
        events = turn(service, uuid4(), message="读状态失败")

        assert event_kinds(events) == ["message", "done"]
        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert "state store down" not in all_text(events)
        assert "任意回答" not in all_text(events)

    def test_interrupt_read_error_fails_closed(self, monkeypatch):
        service, graph = make_service("任意回答")

        async def broken(config):
            raise RuntimeError("state store down")

        monkeypatch.setattr(graph, "aget_state", broken)
        events = turn(service, uuid4(), message="读挂起中断失败")
        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert event_kinds(events) == ["message", "done"]


class RecordingGuard:
    """记录每轮释放租约时是否回滚幂等键；acquire 恒成功"""

    def __init__(self):
        self.released = 0
        self.rollbacks: list[bool] = []

    async def acquire(self, **kwargs):
        return TurnLease(
            status=ACQUIRED,
            lock_key="lock:chat:t",
            idem_key="idem:chat:1:t:m",
            token="tok",
        )

    async def release(self, lease, *, rollback_idempotency=False):
        self.released += 1
        self.rollbacks.append(rollback_idempotency)


def guarded_turn(monkeypatch, service, thread_id, *, message=None, decision=None):
    """走真实 chat_stream/stream_turn，只把租约守卫换成记录器"""

    guard = RecordingGuard()
    monkeypatch.setattr(chat_service_module, "chat_guard", guard)
    events = turn(service, thread_id, message=message, decision=decision)
    return events, guard


class TestFailureLeaseSemantics:
    """失败提示不能当成功：租约释放时按是否可能产生业务副作用决定回滚"""

    def test_generation_failure_keeps_idempotency(self, monkeypatch, isolated_outlets):
        # Graph已启动，工具可能已产生副作用：失败不发已生成内容，也不删除幂等键
        service, _ = make_service(RuntimeError("tool exploded after side effect"))
        events, guard = guarded_turn(monkeypatch, service, uuid4(), message="会失败的轮")

        assert event_kinds(events) == ["message", "done"]
        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert guard.released == 1
        assert guard.rollbacks == [False]
        assert isolated_outlets.memory == [] and isolated_outlets.eval_calls == []

    def test_pending_state_failure_before_graph_is_retryable(self, monkeypatch):
        # Graph尚未启动，没有副作用：可以安全回滚，让同一请求重试不被判重复
        service, graph = make_service("任意回答")

        async def broken(config):
            raise RuntimeError("state store down")

        monkeypatch.setattr(graph, "aget_state", broken)
        events, guard = guarded_turn(monkeypatch, service, uuid4(), message="轮前读失败")

        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert guard.rollbacks == [True]

    def test_state_read_failure_after_graph_keeps_idempotency(self, monkeypatch):
        # 图已跑完、回答可能已生成：读不到状态时不能安全重试同一请求
        graph = build_graph(ScriptedFakeModel(script=["任意回答"]))
        service = ChatService(session=None, agent=graph)
        service.repository = FakeRepository()
        calls = {"n": 0}

        async def flaky_aget_state(config):
            calls["n"] += 1
            if calls["n"] > 1:  # 第一次是轮前读挂起中断，第二次是读最终状态
                raise RuntimeError("state store down: 任意回答")
            return SimpleNamespace(values={}, interrupts=None, tasks=())

        monkeypatch.setattr(graph, "aget_state", flaky_aget_state)
        events, guard = guarded_turn(monkeypatch, service, uuid4(), message="轮后读失败")

        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert guard.rollbacks == [False]

    def test_invalid_credential_is_failure_not_empty(self, monkeypatch, isolated_outlets):
        raw = "审核后被改动的原文，含手机号13812345678"
        agent = FakeAuditedAgent(
            lambda turn_id: audited_values(
                raw, turn_id, digest=content_digest("m1", "审核时的内容")
            )
        )
        events, guard = guarded_turn(
            monkeypatch, service_with(agent), uuid4(), message="问题"
        )

        assert message_texts(events) == [TURN_FAILED_NOTICE]
        assert message_texts(events) != [EMPTY_ANSWER_NOTICE]
        assert "13812345678" not in all_text(events)
        assert guard.rollbacks == [False]
        assert isolated_outlets.memory == []

    def test_client_cancel_after_graph_started_keeps_idempotency(self, monkeypatch):
        # 首条进度到达时图已启动，但最终状态尚未读取：关闭必须中止流并释放租约。
        agent = FakeAuditedAgent(lambda turn_id: audited_values("一款正常回答", turn_id))
        agent.stream = _ProgressStream([
            {"method": "custom", "params": {"data": {"type": "progress", "stage": "processing"}}}
        ])
        service = service_with(agent)
        guard = RecordingGuard()
        monkeypatch.setattr(chat_service_module, "chat_guard", guard)
        request = ChatRequest(thread_id=uuid4(), message="问题")

        async def run():
            generator = service.chat_stream(1, request)
            first = await generator.__anext__()
            await generator.aclose()
            return first

        event = asyncio.run(run())

        assert event.event == "progress"
        assert agent.stream.aborted is True
        assert guard.released == 1
        assert guard.rollbacks == [False]


class TestBlockedPlan:
    def test_high_risk_plan_is_blocked_without_actionable_card(self, isolated_outlets):
        service, graph = make_service(
            text_and_tool("方案如下：", "save_plan", {"reason": HIGH_RISK_REASON})
        )
        thread_id = uuid4()
        events = turn(service, thread_id, message="推荐方案")

        assert event_kinds(events) == ["message", "done"]
        assert message_texts(events) == [BLOCKED_PLAN_NOTICE]
        assert HIGH_RISK_REASON not in all_text(events)
        assert "尚未接入真实人工客服" in BLOCKED_PLAN_NOTICE
        assert SAVED_DECISIONS == []
        assert isolated_outlets.memory == [] and isolated_outlets.eval_calls == []

    def test_approve_request_for_hidden_plan_is_forced_to_reject(self, isolated_outlets):
        service, graph = make_service(
            text_and_tool("方案如下：", "save_plan", {"reason": HIGH_RISK_REASON}),
            "好的，已取消保存",
        )
        thread_id = uuid4()
        turn(service, thread_id, message="推荐方案")

        events = turn(service, thread_id, decision={"action": "approve"})

        assert message_texts(events) == ["好的，已取消保存"]
        assert SAVED_DECISIONS == [FORCED_REJECTION]
        assert HIGH_RISK_REASON not in all_text(events)
        # 线程上不再有挂起中断
        assert snapshot(graph, thread_id).next == ()

    def test_new_message_after_blocked_plan_resolves_pending_interrupt(self):
        service, graph = make_service(
            text_and_tool("方案如下：", "save_plan", {"reason": HIGH_RISK_REASON}),
            "好的，已取消保存",
            "这是新问题的回答",
        )
        thread_id = uuid4()
        assert message_texts(turn(service, thread_id, message="推荐方案")) == [BLOCKED_PLAN_NOTICE]

        events = turn(service, thread_id, message="还有什么推荐")

        assert message_texts(events) == ["这是新问题的回答"]
        # 被拦截的方案已替用户拒绝，工具调用有结果、没有悬空
        assert SAVED_DECISIONS == [FORCED_REJECTION]
        state = snapshot(graph, thread_id)
        assert state.next == ()
        kinds = [type(m).__name__ for m in state.values["messages"]]
        assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "HumanMessage", "AIMessage"]

    def test_history_hides_blocked_card_and_shows_notice(self):
        service, graph = make_service(
            text_and_tool("方案如下：", "save_plan", {"reason": HIGH_RISK_REASON})
        )
        thread_id = uuid4()
        turn(service, thread_id, message="推荐方案")

        history = asyncio.run(make_history_service(graph).get_chat_history(1, str(thread_id)))

        assert history.interrupt is None
        assert [(m.role, m.content) for m in history.messages] == [
            ("user", "推荐方案"),
            ("assistant", BLOCKED_PLAN_NOTICE),
        ]


class TestHistoryProjection:
    def test_history_hides_tool_messages_and_projects_text(self):
        service, graph = make_service(
            text_and_tool("未经审核的前置文本，保证收益", "lookup_clause", {"q": "等待期"}),
            "等待期为180天。[ref-001]，回拨13812345678",
        )
        thread_id = uuid4()
        turn(service, thread_id, message="等待期多久")

        history = asyncio.run(make_history_service(graph).get_chat_history(1, str(thread_id)))

        assert [(m.role, m.content) for m in history.messages] == [
            ("user", "等待期多久"),
            ("assistant", f"等待期为180天。[ref-001]，回拨{MASKED_PHONE}"),
        ]
        (assistant,) = [m for m in history.messages if m.role == "assistant"]
        assert assistant.additional_info["ref-001"]["content"].endswith(f"咨询电话{MASKED_PHONE}")
        assert assistant.additional_info["ref-001"]["product_id"] == 1

    def test_history_projects_unreviewed_text_and_hides_pending_tool_call(self):
        # 状态里留有未经安全节点的assistant正文（如中断前的输出）和带工具调用的中间消息：
        # 刷新历史时前者投影后再展示，后者连同其中的文本与参数一起隐藏
        pending_call = AIMessage(
            "未经审核的工具前置文本，保证收益",
            id="a2",
            tool_calls=[{"name": "save_plan", "args": {"reason": "参数"}, "id": "call-1"}],
        )
        values = {
            "messages": [HumanMessage("推荐方案"), AIMessage("未审核的引导语，这款产品保证收益", id="a1"), pending_call],
        }
        agent = SimpleNamespace(
            aget_state=self._async_state(
                SimpleNamespace(values=values, interrupts=None, tasks=(SimpleNamespace(interrupts=[SimpleNamespace(value={"plan": {}, "confirm_info": "确认？", "action": ["approve"]})]),))
            )
        )
        history = asyncio.run(make_history_service(agent).get_chat_history(1, str(uuid4())))

        assert [(m.role, m.content) for m in history.messages] == [
            ("user", "推荐方案"),
            ("assistant", RISK_DISCLAIMER_TEXT.format("未审核的引导语，这款产品收益存在不确定性")),
        ]
        assert "保证收益" not in json.dumps(history.model_dump(), ensure_ascii=False, default=str)
        assert history.interrupt["action"] == ["approve"]

    @staticmethod
    def _async_state(snapshot_value):
        async def aget_state(config):
            return snapshot_value

        return aget_state

    def test_history_clean_interrupt_is_returned(self):
        service, graph = make_service(
            text_and_tool("方案如下", "save_plan", {"reason": f"保证收益，联系{RAW_PHONE}"})
        )
        thread_id = uuid4()
        turn(service, thread_id, message="推荐方案")

        history = asyncio.run(make_history_service(graph).get_chat_history(1, str(thread_id)))

        assert history.interrupt is not None
        assert history.interrupt["action"] == ["approve", "reject"]
        assert RAW_PHONE not in json.dumps(history.interrupt, ensure_ascii=False)
        assert [m.role for m in history.messages] == ["user"]

    def test_history_leaves_user_input_untouched(self):
        question = f"我的手机号是{RAW_PHONE}，这款产品保证收益吗"
        service, graph = make_service("具体以条款为准。")
        thread_id = uuid4()
        turn(service, thread_id, message=question)

        history = asyncio.run(make_history_service(graph).get_chat_history(1, str(thread_id)))

        assert history.messages[0].role == "user"
        assert history.messages[0].content == question


class _ImportStubModel:
    """导入期替身：intent_router 在模块导入时就会构造模型对象"""

    def with_structured_output(self, schema, **kwargs):
        return self

    def with_config(self, config):
        return self


ROUTES_TAKEN: list[str] = []


class _FakeRouteModel:
    def __init__(self, intent):
        self.intent = intent

    async def ainvoke(self, messages, **kwargs):
        ROUTES_TAKEN.append(self.intent)
        return RouteResult(intent=self.intent, reason="测试路由")


def production_graph_routes(monkeypatch, router):
    def set_route(intent):
        monkeypatch.setattr(router, "route_model", _FakeRouteModel(intent))

    return set_route


def _import_production_orchestrator():
    """导入生产主Graph模块；模型构造替换成导入期替身（导入本身不连接 Milvus）"""

    if "app.agents.orchestrator" in sys.modules:
        return importlib.import_module("app.agents.orchestrator")
    import langchain.chat_models as chat_models

    original = chat_models.init_chat_model
    chat_models.init_chat_model = lambda *args, **kwargs: _ImportStubModel()
    try:
        return importlib.import_module("app.agents.orchestrator")
    finally:
        chat_models.init_chat_model = original


@pytest.fixture
def production_graph(monkeypatch):
    """生产主Graph + 假模型：路由结果可指定，三个子Agent的模型全部是假模型"""

    orchestrator = _import_production_orchestrator()
    advisor = importlib.import_module("app.agents.insurance_advisor")
    claim = importlib.import_module("app.agents.claim")
    chitchat = importlib.import_module("app.agents.chitchat")
    scripts: dict[str, ScriptedFakeModel] = {
        "recommendation_plan": ScriptedFakeModel(script=[]),
        "claim": ScriptedFakeModel(script=[]),
        "chitchat": ScriptedFakeModel(script=[]),
    }
    monkeypatch.setattr(advisor, "init_chat_model", lambda **kwargs: scripts["recommendation_plan"])
    monkeypatch.setattr(claim, "init_chat_model", lambda **kwargs: scripts["claim"])
    monkeypatch.setattr(chitchat, "init_chat_model", lambda **kwargs: scripts["chitchat"])
    graph = asyncio.run(orchestrator.init_insurance_agent(InMemorySaver(), InMemoryStore()))
    service = ChatService(session=None, agent=graph)
    service.repository = FakeRepository()
    set_route = production_graph_routes(monkeypatch, orchestrator.router)
    set_route("recommendation_plan")
    return SimpleNamespace(
        service=service, graph=graph, scripts=scripts, set_route=set_route, routed=ROUTES_TAKEN
    )


class TestProductionGraph:
    """真实主Graph（init_insurance_agent）：生产拓扑下的出口行为"""

    def test_fixed_greeting_through_production_graph(self, production_graph):
        from app.agents.intent_router import SOCIAL_RESPONSES

        events = turn(production_graph.service, uuid4(), message="你好")
        assert message_texts(events) == [SOCIAL_RESPONSES["greeting"]]

    def test_advisor_answer_is_reviewed_before_send(self, production_graph):
        production_graph.scripts["recommendation_plan"].script.extend(
            [f"这款产品保证收益，回拨{RAW_PHONE}"]
        )

        events = turn(production_graph.service, uuid4(), message="推荐产品")
        assert message_texts(events) == [
            f"这款产品收益存在不确定性，回拨{MASKED_PHONE}"
            "\n\n（温馨提示：保险产品的具体权益与赔付条件以保险合同条款为准，请勿仅凭本回复做出投保决定。）"
        ]
        assert RAW_PHONE not in all_text(events)
        assert production_graph.routed == ["recommendation_plan"]

    def test_sensitive_consultation_explanation_passes_review(self, production_graph):
        # 健康告知/既往症的一般合规解释应正常下发，而不是被路由转人工或被安全节点替换
        explanation = (
            "健康告知需要如实填写既往症和体检异常情况，"
            "能否承保由保险公司核保结果决定，不同产品的健康告知要求不同。"
            "具体产品的健康告知和承保条件，可以帮您查询对应条款确认。"
        )
        production_graph.scripts["recommendation_plan"].script.extend([explanation])

        events = turn(
            production_graph.service, uuid4(), message="我有既往症还能买吗，健康告知怎么写"
        )

        assert message_texts(events) == [explanation]
        assert production_graph.routed[-1] == "recommendation_plan"

    def test_handoff_route_reply_passes_and_states_no_real_agent(self, production_graph):
        production_graph.set_route("human_handoff")
        events = turn(production_graph.service, uuid4(), message="我要投诉")

        (text,) = message_texts(events)
        assert text == HANDOFF_REPLY
        assert "尚未接入真实人工客服" in text
        # 不再宣称已记录需求或已建工单
        assert "您的需求已记录" not in text
        assert "工单" not in text

    def test_severe_answer_ends_turn_without_handoff_loop(self, production_graph):
        production_graph.scripts["recommendation_plan"].script.extend(["放心，不用健康告知，直接投保就行"])
        thread_id = uuid4()
        events = turn(production_graph.service, thread_id, message="能不告知吗")

        assert message_texts(events) == [SEVERE_NOTICE]
        # 高危替换后直接结束：没有再追加一条转人工话术
        values = snapshot(production_graph.graph, thread_id).values
        ai_messages = [m for m in values["messages"] if isinstance(m, AIMessage) and m.text]
        assert [m.text for m in ai_messages] == [SEVERE_NOTICE]
        assert values["active_workflow"] == "human_handoff"


class _ProgressStream(FakeStream):
    """按脚本回放自定义事件，用于验证进度白名单与转发时序"""

    def __init__(self, events):
        super().__init__()
        self._events = events

    async def __aiter__(self):
        for item in self._events:
            yield item


def progress_stages(events):
    return [event.data["stage"] for event in events if event.event == "progress"]


class TestProgressEvents:
    """真实执行阶段的进度：白名单、去重、实时先于最终回答，且不夹带生成内容"""

    def test_progress_is_whitelisted_deduped_and_sent_before_answer(self):
        raw_progress_text = "原始生成内容与工具参数都不能出口"
        agent = FakeAuditedAgent(
            lambda turn_id: audited_values("已审核的回答", turn_id)
        )
        agent.stream = _ProgressStream(
            [
                {
                    "method": "custom",
                    "params": {
                        "data": {
                            "type": "progress",
                            "stage": "retrieval",
                            "text": raw_progress_text,
                            "args": {"phone": RAW_PHONE},
                        }
                    },
                },
                # 连续重复阶段只保留一条
                {"method": "custom", "params": {"data": {"type": "progress", "stage": "retrieval"}}},
                {"method": "custom", "params": {"data": {"type": "progress", "stage": "calculation"}}},
                # 计算后再次检索：允许更新回检索
                {"method": "custom", "params": {"data": {"type": "progress", "stage": "retrieval"}}},
                # 未知阶段与额外字段都不出口
                {"method": "custom", "params": {"data": {"type": "progress", "stage": "unknown"}}},
                {
                    "method": "messages",
                    "params": {"data": [{"event": "message-finish", "usage": {"input_tokens": 3, "output_tokens": 2}}]},
                },
            ]
        )

        events = turn(service_with(agent), uuid4(), message="问题")

        assert event_kinds(events, include_progress=True) == [
            "progress",
            "progress",
            "progress",
            "message",
            "done",
        ]
        assert progress_stages(events) == ["retrieval", "calculation", "retrieval"]
        # 只转发固定 stage 字段
        assert all(event.data == {"stage": event.data["stage"]} for event in events if event.event == "progress")
        # 进度实时先于最终回答到达
        first_message = next(i for i, event in enumerate(events) if event.event == "message")
        assert all(
            i < first_message for i, event in enumerate(events) if event.event == "progress"
        )
        assert raw_progress_text not in all_text(events)
        assert RAW_PHONE not in all_text(events)

    def test_real_tool_reports_retrieval_but_not_unexecuted_calculation(self, monkeypatch):
        # 导入生产主Graph（导入期不连接 Milvus），直接使用生产条款工具
        _import_production_orchestrator()
        import app.agents.tools.clause as clause_module
        from langchain_core.utils.function_calling import convert_to_openai_tool

        # 真模型绑定工具时会生成 JSON Schema；runtime 必须作为内部注入参数排除。
        specification = convert_to_openai_tool(clause_module.retrieve_insurance_clause)
        assert "runtime" not in specification["function"]["parameters"]["properties"]

        async def fake_resolve(product_name):
            return 1

        async def fake_search(query, k, product_id, key_query=None):
            return {
                "ref-001": {
                    "product_id": 1,
                    "clause_name": "测试医疗险条款",
                    "section_path": "1",
                    "content": "等待期为180天。",
                }
            }

        monkeypatch.setattr(clause_module, "_resolve_product_id", fake_resolve)
        monkeypatch.setattr(clause_module, "_search_clauses", fake_search)
        monkeypatch.setattr(clause_module, "record_contexts", lambda contexts: None)

        model = ScriptedFakeModel(
            script=[
                text_and_tool(
                    "", "retrieve_insurance_clause", {"query": "等待期", "product_name": "测试医疗险"}
                ),
                "等待期为180天。[ref-001]",
            ]
        )

        async def route_node(state: InsuranceAgentState, runtime: Runtime[InsuranceAgentContext]):
            emit_progress("processing")
            return Command(update={"active_workflow": "recommendation_plan"}, goto="advisor")

        builder = StateGraph(InsuranceAgentState, context_schema=InsuranceAgentContext)
        builder.add_node("route", route_node)
        builder.add_node(
            "advisor",
            create_agent(
                model,
                tools=[clause_module.retrieve_insurance_clause],
                checkpointer=True,
                context_schema=InsuranceAgentContext,
                system_prompt="测试用子Agent",
            ),
        )
        builder.add_node("safety", safety_node)
        builder.add_edge(START, "route")
        builder.add_edge("advisor", "safety")
        graph = builder.compile(checkpointer=InMemorySaver())
        service = ChatService(session=None, agent=graph)
        service.repository = FakeRepository()

        events = turn(service, uuid4(), message="等待期多久")

        # 完整序列：真实工具阶段出现，未执行的保费计算阶段不出现
        assert event_kinds(events, include_progress=True) == [
            "progress",
            "progress",
            "progress",
            "message",
            "additional_info",
            "done",
        ]
        assert progress_stages(events) == ["processing", "retrieval", "review"]
        assert "calculation" not in progress_stages(events)

    def test_main_graph_reports_route_and_review(self, production_graph):
        production_graph.scripts["recommendation_plan"].script.extend(["普通回答"])

        events = turn(production_graph.service, uuid4(), message="推荐产品")

        # 主图真实经过 route 与 safety：进度先于最终回答
        assert event_kinds(events, include_progress=True) == ["progress", "progress", "message", "done"]
        assert progress_stages(events) == ["processing", "review"]
        assert message_texts(events) == ["普通回答"]
