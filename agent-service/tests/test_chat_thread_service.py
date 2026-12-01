"""ChatThreadService 测试：不同用户只能取到自己的会话历史；历史读取做安全投影

历史读取是与实时SSE同级的出口：带工具调用的中间消息不展示，assistant正文、
引用与未完成的确认卡片先做安全投影再下发（与实时出口一致）。
"""

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import app.modules.chat_thread.service as thread_service_module
from app.agents.output_safety import BLOCKED_CONTENT, BLOCKED_PLAN_NOTICE
from app.agents.safety import RISK_DISCLAIMER, SEVERE_NOTICE
from app.modules.chat_thread.exceptions import ChatThreadNotFound
from app.modules.chat_thread.service import ChatThreadService


class FakeChatThreadRepository:
    """内存版会话仓库，required_owner语义与真实SQL一致（id+user_id双条件）"""

    def __init__(self, threads: list[SimpleNamespace]):
        self.threads = threads

    async def required_owner(self, user_id: int, thread_id: str):
        return next(
            (
                t
                for t in self.threads
                if t.user_id == user_id and str(t.id) == thread_id
            ),
            None,
        )


class FakeSession:
    """get_chat_history不需要事务，session不会被使用"""

    pass


class FakeAgent:
    """假CompiledStateGraph：模拟checkpointer按thread_id存取互不相通的快照"""

    def __init__(self, states: dict[str, dict]):
        self.states = states
        # 记录取快照的thread_id，用于验证越权时根本不会碰状态数据
        self.calls: list[str] = []

    async def aget_state(self, config: dict) -> SimpleNamespace:
        thread_id = config["configurable"]["thread_id"]
        self.calls.append(thread_id)
        values = self.states.get(thread_id, {})
        return SimpleNamespace(values=values, interrupts=None, tasks=())


def make_thread(user_id: int) -> SimpleNamespace:
    return SimpleNamespace(id=uuid4(), user_id=user_id, title=f"用户{user_id}的会话")


def make_state(question: str, answer: str) -> dict:
    return {
        "messages": [
            HumanMessage(question),
            AIMessage(answer, id="ai-1"),
        ],
        "additional_info": {"ai-1": {"sources": []}},
    }


def make_service(
    threads: list[SimpleNamespace], agent: FakeAgent
) -> ChatThreadService:
    service = ChatThreadService(session=FakeSession(), agent=agent)
    # 替换为内存仓库，隔离数据库依赖
    service.repository = FakeChatThreadRepository(threads)
    return service


class TestGetChatHistoryUserIsolation:
    def test_owner_reads_own_history(self):
        thread = make_thread(user_id=1)
        service = make_service([thread], FakeAgent({str(thread.id): make_state("A的问题", "A的回答")}))

        history = asyncio.run(service.get_chat_history(user_id=1, thread_id=str(thread.id)))

        assert [(m.role, m.content) for m in history.messages] == [
            ("user", "A的问题"),
            ("assistant", "A的回答"),
        ]
        # AI消息的引用信息按消息id正确关联
        assert history.messages[1].additional_info == {"sources": []}

    def test_other_user_gets_404_and_never_touches_state(self):
        # 用户2拿用户1的thread_id查历史 → 校验失败直接404
        thread = make_thread(user_id=1)
        agent = FakeAgent({str(thread.id): make_state("A的问题", "A的回答")})
        service = make_service([thread], agent)

        with pytest.raises(ChatThreadNotFound):
            asyncio.run(service.get_chat_history(user_id=2, thread_id=str(thread.id)))

        # 关键保证：越权请求连状态快照都没有读（在required_owner就拦下了）
        assert agent.calls == []

    def test_different_users_get_different_histories(self):
        # 两个用户各自会话的历史互不相同
        thread_1 = make_thread(user_id=1)
        thread_2 = make_thread(user_id=2)
        service = make_service(
            [thread_1, thread_2],
            FakeAgent(
                {
                    str(thread_1.id): make_state("重疾险怎么选", "建议关注保额和缴费期"),
                    str(thread_2.id): make_state("理赔进度", "您的理赔已在审核中"),
                }
            ),
        )

        history_1 = asyncio.run(service.get_chat_history(user_id=1, thread_id=str(thread_1.id)))
        history_2 = asyncio.run(service.get_chat_history(user_id=2, thread_id=str(thread_2.id)))

        assert [m.content for m in history_1.messages] == ["重疾险怎么选", "建议关注保额和缴费期"]
        assert [m.content for m in history_2.messages] == ["理赔进度", "您的理赔已在审核中"]

    def test_unknown_thread_gets_404(self):
        # 会话不存在时同样返回404，不泄露会话是否存在
        service = make_service([], FakeAgent({}))

        with pytest.raises(ChatThreadNotFound):
            asyncio.run(service.get_chat_history(user_id=1, thread_id=str(uuid4())))


def state_agent(values, interrupts=None):
    """假CompiledStateGraph：直接返回给定的状态值与挂起中断"""

    agent = FakeAgent({})
    snapshot = SimpleNamespace(values=values, interrupts=interrupts, tasks=())

    async def aget_state(config):
        return snapshot

    agent.aget_state = aget_state
    return agent


def history_of(values, interrupts=None):
    thread = make_thread(user_id=1)
    service = make_service([thread], state_agent(values, interrupts))
    return asyncio.run(service.get_chat_history(user_id=1, thread_id=str(thread.id)))


def dump(history):
    return json.dumps(history.model_dump(), ensure_ascii=False, default=str)


class TestHistorySafetyProjection:
    def test_tool_call_messages_are_hidden_with_their_text_and_args(self):
        values = {
            "messages": [
                HumanMessage("推荐方案"),
                AIMessage(
                    "未经审核的前置文本，这款产品保证收益",
                    id="a-tool",
                    tool_calls=[
                        {"name": "save_plan", "args": {"reason": "无需健康告知"}, "id": "call-1"}
                    ],
                ),
                AIMessage("方案已保存，回拨13812345678", id="a-final"),
            ]
        }
        history = history_of(values)

        assert [(m.id, m.role, m.content) for m in history.messages] == [
            (None, "user", "推荐方案"),
            ("a-final", "assistant", "方案已保存，回拨138****5678"),
        ]
        text = dump(history)
        assert "保证收益" not in text
        assert "无需健康告知" not in text
        assert "13812345678" not in text

    def test_unreviewed_assistant_text_is_projected(self):
        values = {
            "messages": [
                HumanMessage("问题"),
                AIMessage("这款产品保证收益", id="a-1"),
                AIMessage("放心，不用健康告知，直接投保就行", id="a-2"),
                AIMessage("正常回答", id="a-3"),
            ]
        }
        history = history_of(values)

        contents = [m.content for m in history.messages if m.role == "assistant"]
        assert contents == [
            "这款产品收益存在不确定性" + RISK_DISCLAIMER,
            SEVERE_NOTICE,
            "正常回答",
        ]

    def test_additional_info_is_projected_per_message(self):
        values = {
            "messages": [HumanMessage("问题"), AIMessage("回答", id="a-1")],
            "additional_info": {
                "a-1": {
                    "ref-001": {
                        "product_id": 3,
                        "content": "条款原文，咨询13812345678，这款产品保证收益",
                    }
                }
            },
        }
        history = history_of(values)

        (assistant,) = [m for m in history.messages if m.role == "assistant"]
        source = assistant.additional_info["ref-001"]
        assert source["product_id"] == 3
        assert source["content"] == "条款原文，咨询138****5678，这款产品收益存在不确定性"

    def test_blocked_interrupt_is_hidden_and_replaced_by_notice(self):
        raw_reason = "无需健康告知即可投保"
        values = {"messages": [HumanMessage("推荐方案"), AIMessage("引导语", id="a-0")]}
        interrupts = [
            SimpleNamespace(
                value={
                    "plan": {
                        "plan_name": "方案",
                        "items": [{"product_id": 7, "recommendation_reason": raw_reason}],
                    },
                    "confirm_info": "是否确认保存这份保险推荐方案？",
                    "action": ["approve", "reject"],
                }
            )
        ]
        history = history_of(values, interrupts)

        assert history.interrupt is None
        assert history.messages[-1].role == "assistant"
        assert history.messages[-1].content == BLOCKED_PLAN_NOTICE
        assert raw_reason not in dump(history)

    def test_clean_interrupt_is_returned_with_sanitized_strings(self):
        interrupts = [
            SimpleNamespace(
                value={
                    "plan": {
                        "plan_name": "家庭方案",
                        "items": [
                            {
                                "product_id": 7,
                                "annual_premium_budget": "3000.00",
                                "recommendation_reason": "保证收益，联系13812345678",
                            }
                        ],
                    },
                    "confirm_info": "是否确认保存这份保险推荐方案？",
                    "action": ["approve", "reject"],
                }
            )
        ]
        history = history_of({"messages": [HumanMessage("推荐方案")]}, interrupts)

        payload = history.interrupt
        assert payload["action"] == ["approve", "reject"]
        item = payload["plan"]["items"][0]
        assert item["product_id"] == 7
        assert item["annual_premium_budget"] == "3000.00"
        assert item["recommendation_reason"] == "收益存在不确定性，联系138****5678"
        assert [m.role for m in history.messages] == ["user"]

    def test_interrupt_given_as_plain_dict_is_also_blocked(self):
        interrupts = [{"plan": {"summary": "带病投保没事"}, "confirm_info": "确认？", "action": ["approve"]}]
        history = history_of({"messages": [HumanMessage("推荐方案")]}, interrupts)
        assert history.interrupt is None
        assert history.messages[-1].content == BLOCKED_PLAN_NOTICE

    def test_user_input_is_returned_untouched(self):
        question = "我的手机号13812345678，能保证收益吗，怎么隐瞒病史"
        history = history_of({"messages": [HumanMessage(question), AIMessage("回答", id="a-1")]})
        assert history.messages[0].role == "user"
        assert history.messages[0].content == question

    def test_projection_failure_hides_only_the_failing_content(self, monkeypatch):
        values = {
            "messages": [HumanMessage("问题"), AIMessage("回答", id="a-1")],
            "additional_info": {"a-1": {"k": "v"}},
        }

        def boom(text):
            raise RuntimeError("projection down")

        monkeypatch.setattr(thread_service_module, "project_history_text", boom)
        monkeypatch.setattr(thread_service_module, "project_payload", boom)
        history = history_of(values)

        assert [(m.role, m.content) for m in history.messages] == [
            ("user", "问题"),
            ("assistant", BLOCKED_CONTENT),
        ]
        assert history.messages[1].additional_info == {"content": BLOCKED_CONTENT}
