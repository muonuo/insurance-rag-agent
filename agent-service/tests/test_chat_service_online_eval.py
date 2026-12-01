"""ChatService 在线评测接线测试：上下文捕获、已审核回答、trace_id传递与失败隔离

服务层不再信任事件流里的文本：交给评测与记忆的回答取自checkpoint中经安全节点
审核的那条消息。这里的假Agent按同一约定伪造状态（审核凭据绑定本次调用的turn_id）。
"""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import app.modules.chat.service as chat_service_module
from langchain_core.messages import AIMessage

from app.agents.safety import content_digest
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService
# 直接用core里的捕获钩子：导入 app.rag 包会在导入时连接真实Milvus
from app.core.capture import record_contexts


class FakeStream:
    """假事件流：迭代过程中模拟工具调用写入检索上下文"""

    def __init__(self, events, interrupts=None, contexts=None):
        self.events = events
        self._interrupts = interrupts or []
        self._contexts = contexts or []

    async def __aiter__(self):
        for context in self._contexts:
            record_contexts([context])
        for event in self.events:
            yield event

    async def interrupts(self):
        return self._interrupts


class FakeAgent:
    """假CompiledStateGraph：把事件流里的文本当作「已通过安全节点审核」的最终回答写进状态"""

    def __init__(self, stream, active_workflow="chitchat"):
        self.stream = stream
        self.updated: list[dict] = []
        self.active_workflow = active_workflow
        self.turn_ids: list[str] = []

    async def astream_events(self, *args, **kwargs):
        self.turn_ids.append(kwargs["context"].turn_id)
        return self.stream

    async def aupdate_state(self, config, value):
        self.updated.append(value)

    def _reviewed_values(self):
        parts: list[str] = []
        message_id = None
        for event in self.stream.events:
            data = event.get("params", {}).get("data", [{}])[0]
            if isinstance(data, AIMessage):
                parts.append(data.text)
                message_id = data.id or message_id
            elif isinstance(data, dict):
                if data.get("event") == "message-start" and data.get("id"):
                    message_id = data["id"]
                delta = data.get("delta")
                if delta and delta.get("text"):
                    parts.append(delta["text"])
        answer = "".join(parts)
        return {
            "active_workflow": self.active_workflow,
            "messages": [AIMessage(answer, id=message_id)],
            "safety_audit": {
                "turn_id": self.turn_ids[-1],
                "message_id": message_id,
                "digest": content_digest(message_id, answer),
                "verdict": "passed",
            },
        }

    async def aget_state(self, config):
        # 轮前读挂起中断时还没有本轮调用：返回空状态
        values = self._reviewed_values() if self.turn_ids else {}
        return SimpleNamespace(values=values, interrupts=None, tasks=())


class FakeRepository:
    async def required_owner(self, user_id, thread_id):
        return SimpleNamespace(id=thread_id, user_id=user_id)


def make_service(events, *, contexts=None, interrupts=None, active_workflow="chitchat"):
    agent = FakeAgent(
        FakeStream(events, interrupts=interrupts, contexts=contexts),
        active_workflow=active_workflow,
    )
    service = ChatService(session=None, agent=agent)
    service.repository = FakeRepository()
    return service, agent


def deltas(*texts):
    """构造 message-start + 增量 + message-finish 事件序列"""
    events = [{"method": "messages", "params": {"data": [{"event": "message-start", "id": "m1"}]}}]
    events += [
        {"method": "messages", "params": {"data": [{"delta": {"text": text}}]}}
        for text in texts
    ]
    events.append(
        {
            "method": "messages",
            "params": {
                "data": [
                    {
                        "event": "message-finish",
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    }
                ]
            },
        }
    )
    return events


async def consume(service, request, user_id=1):
    return [item async for item in service.chat_stream(user_id, request)]


class TestChatStreamEvalWiring:
    def test_schedules_with_contexts_answer_and_trace_id(self, monkeypatch):
        scheduled: list[dict] = []
        monkeypatch.setattr(chat_service_module, "create_langfuse_handler", lambda: SimpleNamespace(last_trace_id="trace-1"))
        monkeypatch.setattr(
            chat_service_module,
            "maybe_schedule_eval",
            lambda **kwargs: scheduled.append(kwargs),
        )

        service, agent = make_service(
            deltas("免赔额", "是1万元"),
            contexts=["条款A", "条款A"],
        )
        request = ChatRequest(thread_id=uuid4(), message="免赔额多少")

        events = asyncio.run(consume(service, request))

        # SSE 正常结束
        assert events[-1].event == "done"
        assert len(scheduled) == 1
        call = scheduled[0]
        # 上下文按顺序去重
        assert call["contexts"] == ["条款A"]
        assert call["answer"] == "免赔额是1万元"
        assert call["trace_id"] == "trace-1"
        assert call["user_input"] == "免赔额多少"
        assert call["has_interrupt"] is False
        assert call["is_decision"] is False

    def test_schedule_exception_does_not_break_done(self, monkeypatch):
        monkeypatch.setattr(chat_service_module, "create_langfuse_handler", lambda: None)

        def boom(**kwargs):
            raise RuntimeError("scheduler down")

        monkeypatch.setattr(chat_service_module, "maybe_schedule_eval", boom)

        service, _ = make_service(deltas("回复"))
        request = ChatRequest(thread_id=uuid4(), message="问题")

        events = asyncio.run(consume(service, request))
        assert events[-1].event == "done"

    def test_interrupt_turn_is_not_evaluated(self, monkeypatch):
        # 中断轮没有经过安全节点的最终回答：不送评测，只下发中断
        scheduled: list[dict] = []
        monkeypatch.setattr(chat_service_module, "create_langfuse_handler", lambda: SimpleNamespace(last_trace_id="trace-1"))
        monkeypatch.setattr(
            chat_service_module,
            "maybe_schedule_eval",
            lambda **kwargs: scheduled.append(kwargs),
        )

        service, _ = make_service(
            deltas("请确认方案"),
            interrupts=[SimpleNamespace(value={"plan": {}})],
        )
        request = ChatRequest(thread_id=uuid4(), message="推荐方案")

        events = asyncio.run(consume(service, request))
        assert scheduled == []
        assert [(e.event, e.data) for e in events] == [
            ("interrupt", {"plan": {}}),
            ("done", "END"),
        ]

    def test_decision_turn_passes_flag(self, monkeypatch):
        scheduled: list[dict] = []
        monkeypatch.setattr(chat_service_module, "create_langfuse_handler", lambda: None)
        monkeypatch.setattr(
            chat_service_module,
            "maybe_schedule_eval",
            lambda **kwargs: scheduled.append(kwargs),
        )

        service, _ = make_service(deltas("已保存"))
        request = ChatRequest(thread_id=uuid4(), decision={"action": "approve"})

        asyncio.run(consume(service, request))
        assert scheduled[0]["is_decision"] is True

    def test_no_handler_means_no_trace_id(self, monkeypatch):
        scheduled: list[dict] = []
        monkeypatch.setattr(chat_service_module, "create_langfuse_handler", lambda: None)
        monkeypatch.setattr(
            chat_service_module,
            "maybe_schedule_eval",
            lambda **kwargs: scheduled.append(kwargs),
        )

        service, _ = make_service(deltas("回复"), contexts=["条款"])
        request = ChatRequest(thread_id=uuid4(), message="问题")

        asyncio.run(consume(service, request))
        # 交给 maybe_schedule_eval 的守卫去跳过
        assert scheduled[0]["trace_id"] is None


class TestWholeMessageMeta:
    """完整AIMessage（寒暄/个性化问候）也要能下发meta事件供前端反馈"""

    def whole_message_events(self):
        # 寒暄路径：route_node直接返回完整AIMessage，无message-start/delta/finish
        return [
            {
                "method": "messages",
                "params": {"data": [AIMessage(content="你好呀，好久没聊了！", id="msg-greet")]},
            }
        ]

    def _meta_events(self, events):
        return [e for e in events if e.event == "meta"]

    def test_whole_message_with_trace_emits_meta(self, monkeypatch):
        # 个性化问候有LLM调用→有trace，应下发meta
        monkeypatch.setattr(
            chat_service_module,
            "create_langfuse_handler",
            lambda: SimpleNamespace(last_trace_id="trace-greet"),
        )
        monkeypatch.setattr(chat_service_module, "maybe_schedule_eval", lambda **kw: None)

        service, _ = make_service(self.whole_message_events())
        request = ChatRequest(thread_id=uuid4(), message="你好")

        events = asyncio.run(consume(service, request))
        meta = self._meta_events(events)

        assert len(meta) == 1
        assert meta[0].data == {"message_id": "msg-greet"}

    def test_whole_message_without_trace_skips_meta(self, monkeypatch):
        # 固定寒暄无LLM调用→无trace，不下发meta（前端不渲染反馈按钮）
        monkeypatch.setattr(chat_service_module, "create_langfuse_handler", lambda: None)
        monkeypatch.setattr(chat_service_module, "maybe_schedule_eval", lambda **kw: None)

        service, _ = make_service(self.whole_message_events())
        request = ChatRequest(thread_id=uuid4(), message="谢谢")

        events = asyncio.run(consume(service, request))
        assert self._meta_events(events) == []

    def test_whole_message_still_yields_content(self, monkeypatch):
        # 完整消息仍正常推给前端
        monkeypatch.setattr(
            chat_service_module,
            "create_langfuse_handler",
            lambda: SimpleNamespace(last_trace_id="trace-greet"),
        )
        monkeypatch.setattr(chat_service_module, "maybe_schedule_eval", lambda **kw: None)

        service, _ = make_service(self.whole_message_events())
        request = ChatRequest(thread_id=uuid4(), message="你好")

        events = asyncio.run(consume(service, request))
        message_events = [e for e in events if e.event == "message"]
        assert message_events[0].data == "你好呀，好久没聊了！"

    def test_fixed_workflow_skips_meta_even_with_trace(self, monkeypatch):
        # human_handoff/fallback等固定话术即使有trace（route识别意图的LLM调用）也不开放反馈
        monkeypatch.setattr(
            chat_service_module,
            "create_langfuse_handler",
            lambda: SimpleNamespace(last_trace_id="trace-handoff"),
        )
        monkeypatch.setattr(chat_service_module, "maybe_schedule_eval", lambda **kw: None)

        for workflow in ("human_handoff", "fallback"):
            service, _ = make_service(
                self.whole_message_events(), active_workflow=workflow
            )
            request = ChatRequest(thread_id=uuid4(), message="我要投诉")

            events = asyncio.run(consume(service, request))
            assert self._meta_events(events) == []
