from uuid import UUID

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.memory import session_memory
from app.agents.output_safety import (
    BLOCKED_CONTENT,
    BLOCKED_PLAN_NOTICE,
    interrupt_value,
    project_interrupt,
    project_history_text,
    project_payload,
)
from .exceptions import ChatThreadNotFound
from .repository import ChatThreadRepository
from .models import ChatThread
from .schemas import ChatHistoryResponse, ChatMessageResponse


def _project_history_text(text: str) -> str:
    """历史assistant正文的安全投影；投影本身出错时按未通过审核处理"""

    try:
        return project_history_text(text)
    except Exception:
        return BLOCKED_CONTENT


def _project_history_info(info) -> dict:
    """历史引用信息的安全投影；投影本身出错时按未通过审核处理"""

    try:
        projected = project_payload(info)
        return projected if isinstance(projected, dict) else {"content": BLOCKED_CONTENT}
    except Exception:
        return {"content": BLOCKED_CONTENT}

class ChatThreadService:

    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.agent = agent

    async def add(self, user_id: int , title: str) -> ChatThread:
        # 用上下文管理，开启事务，运行完成，自动commit，出现异常，自动rollback
        async with self.session.begin():
            # 创建对象，对象 映射 到数据库 一条数据
            chat_thread = ChatThread(user_id = user_id, title = title)
            # 新增对象，就是插入一条数据
            await self.repository.add(chat_thread)

            return chat_thread

    async def list_by_user(self, user_id: int):
        return await self.repository.list_by_user_id(user_id)

    async def remove(self, user_id: int, id: str):
        async with self.session.begin():
            # 1.查询会话，校验会话是否属于当前用户
            chat_thread = await self.repository.required_owner(user_id, id)
            if not chat_thread:
                raise ChatThreadNotFound()
            # 2.删除会话的历史消息（State的所有的快照）
            await self.agent.checkpointer.adelete_thread(id)
            # 3.删除会话
            await self.repository.delete(chat_thread)
            # 4.清理Redis会话短期记忆缓存（失败由invalidate内部吞掉）
            await session_memory.invalidate(str(id))

    async def rename(self, user_id: int , id: str, title: str):
        async with self.session.begin():
            # 1.查询会话，校验会话是否属于当前用户
            chat_thread = await self.repository.required_owner(user_id, id)
            if not chat_thread:
                # raise: 就是指扔出去一个异常，代码会立刻终止，结束运行，把异常扔给调用者
                raise ChatThreadNotFound()
            # 2.修改标题
            chat_thread.title = title
            # 3.刷新数据
            await self.session.flush()
            await self.session.refresh(chat_thread)
            # 4.返回
            return chat_thread

    async def get_chat_history(self, user_id: int, thread_id: str):
        # 1.校验当前会话是否属于当前用户
        chat_thread = await self.repository.required_owner(user_id, thread_id)
        if not chat_thread:
            # raise: 就是指扔出去一个异常，代码会立刻终止，结束运行，把异常扔给调用者
            raise ChatThreadNotFound()
        # 2.查询会话历史
        config = {"configurable": {"thread_id": thread_id}}
        state_snapshot = await self.agent.aget_state(config)
        values = state_snapshot.values or {}

        # 3.取出引用信息（key为AI消息id）
        additional_infos = values.get("additional_info") or {}

        # 4.封装历史消息，按消息id关联引用信息
        # 历史读取是与实时SSE同级的出口，做同样的安全投影：工具调用等中间消息不展示
        # （其中的文本与参数没有经过安全节点），assistant正文与引用先投影再下发
        messages = []
        for message in values.get('messages', []):
            # 判断类型，决定role
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                if message.tool_calls or not message.text:
                    continue
                role = "assistant"
            else:
                continue

            if message.text:
                info = additional_infos.get(message.id)
                messages.append(
                    ChatMessageResponse(
                        id=message.id,
                        role=role,
                        # 用户输入不属于模型输出脱敏范围，原样返回
                        content=message.text if role == "user" else _project_history_text(message.text),
                        additional_info=_project_history_info(info) if role == "assistant" and info is not None else None,
                    )
                )

        # 5.取出未处理完成的interrupt（如方案确认），防止用户中断后丢失
        interrupts = None
        if getattr(state_snapshot, "interrupts", None):
            interrupts = state_snapshot.interrupts
        elif getattr(state_snapshot, "tasks", None):
            for task in state_snapshot.tasks:
                if getattr(task, "interrupts", None):
                    interrupts = task.interrupts
                    break

        # 6.未完成的确认卡片同样过安全投影：被拦截的高危方案刷新后也不能变成可操作卡片
        interrupt = None
        if interrupts:
            try:
                interrupt, blocked = project_interrupt(interrupt_value(interrupts[0]))
            except Exception:
                interrupt, blocked = None, True
            if blocked:
                interrupt = None
                messages.append(
                    ChatMessageResponse(id=None, role="assistant", content=BLOCKED_PLAN_NOTICE)
                )

        return ChatHistoryResponse(
            thread_id = thread_id,
            messages = messages,
            interrupt = interrupt,
        )
