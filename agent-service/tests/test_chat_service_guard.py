"""ChatService 接入会话租约的行为：冲突时拒绝、异常时也释放租约"""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.idempotency import ACQUIRED, BUSY, DUPLICATE, TurnLease
from app.modules.chat.exceptions import DuplicateRequestError, ThreadBusyError
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService


class FakeGuard:
    """模拟三种租约：被拒时不持有锁，成功时才带 lock_key"""

    def __init__(self, status):
        self.status = status
        self.released = 0
        self.rollbacks: list[bool] = []

    @property
    def lease(self) -> TurnLease:
        if self.status == ACQUIRED:
            return TurnLease(status=ACQUIRED, lock_key="lock:chat:t", token="tok")
        return TurnLease(status=self.status)

    async def acquire(self, **kwargs):
        return self.lease

    async def release(self, lease, *, rollback_idempotency=False):
        self.released += 1
        self.rollbacks.append(rollback_idempotency)


class FakeRepository:
    async def required_owner(self, user_id, thread_id):
        return SimpleNamespace(id=thread_id)


def make_service() -> ChatService:
    """绕开 __init__（它会建真实仓储），只注入后续用得到的依赖"""

    service = ChatService.__new__(ChatService)
    service.repository = FakeRepository()
    service.agent = None
    return service


async def drain(generator):
    async for _ in generator:
        pass


def test_busy_thread_is_rejected(monkeypatch):
    guard = FakeGuard(BUSY)
    monkeypatch.setattr("app.modules.chat.service.chat_guard", guard)
    service = make_service()
    request = ChatRequest(thread_id=uuid4(), message="你好")

    with pytest.raises(ThreadBusyError):
        asyncio.run(drain(service.chat_stream(1, request)))

    # 被拒绝的请求没有拿到锁，不应调用释放
    assert guard.released == 0


def test_duplicate_request_is_rejected(monkeypatch):
    guard = FakeGuard(DUPLICATE)
    monkeypatch.setattr("app.modules.chat.service.chat_guard", guard)
    service = make_service()
    request = ChatRequest(thread_id=uuid4(), message="你好", client_message_id="m-1")

    with pytest.raises(DuplicateRequestError):
        asyncio.run(drain(service.chat_stream(1, request)))

    assert guard.released == 0


def test_begin_turn_raises_before_response_is_created(monkeypatch):
    """路由器在构造 SSE 响应前调用 begin_turn，异常应直接抛出（能返回真实 409）"""

    guard = FakeGuard(BUSY)
    monkeypatch.setattr("app.modules.chat.service.chat_guard", guard)
    service = make_service()
    request = ChatRequest(thread_id=uuid4(), message="你好")

    with pytest.raises(ThreadBusyError):
        asyncio.run(service.begin_turn(1, request))


def test_successful_turn_keeps_idempotency_key(monkeypatch):
    guard = FakeGuard(ACQUIRED)
    monkeypatch.setattr("app.modules.chat.service.chat_guard", guard)
    service = make_service()
    request = ChatRequest(thread_id=uuid4(), message="你好")

    async def empty_turn(user_id, chat_request, status=None):
        return
        yield  # pragma: no cover - 保持异步生成器语义

    service._stream_turn = empty_turn  # type: ignore[method-assign]

    asyncio.run(drain(service.chat_stream(1, request)))

    assert guard.rollbacks == [False]


def test_lease_released_when_turn_raises(monkeypatch):
    guard = FakeGuard(ACQUIRED)
    monkeypatch.setattr("app.modules.chat.service.chat_guard", guard)
    service = make_service()
    request = ChatRequest(thread_id=uuid4(), message="你好")

    async def boom(user_id, chat_request, status=None):
        raise RuntimeError("agent down")
        yield  # pragma: no cover - 保持异步生成器语义

    service._stream_turn = boom  # type: ignore[method-assign]

    with pytest.raises(RuntimeError):
        asyncio.run(drain(service.chat_stream(1, request)))

    assert guard.released == 1
    # 本轮没跑完，必须回滚幂等键，否则用户重试会被判为重复提交
    assert guard.rollbacks == [True]
