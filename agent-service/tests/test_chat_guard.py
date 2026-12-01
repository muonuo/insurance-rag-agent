"""会话并发保护测试：锁互斥、幂等拦截、释放安全与 Redis 故障降级"""

import asyncio

import pytest

from app.core.idempotency import ACQUIRED, BUSY, DUPLICATE, ChatGuard


class FakeRedis:
    """只实现会话锁用到的 set(nx)/eval 语义"""

    def __init__(self, fail: bool = False):
        self.data: dict[str, str] = {}
        self.fail = fail

    def _check(self):
        if self.fail:
            raise RuntimeError("redis down")

    async def set(self, key, value, nx=False, ex=None):
        self._check()
        if nx and key in self.data:
            return None
        self.data[key] = value
        return True

    async def eval(self, script, numkeys, key, token):
        self._check()
        if self.data.get(key) == token:
            del self.data[key]
            return 1
        return 0


def make_guard(client, enabled=True) -> ChatGuard:
    guard = ChatGuard(
        url="redis://fake/0",
        lock_ttl=120,
        idempotency_ttl=600,
        enabled=enabled,
    )
    guard._client = client
    return guard


class TestAcquire:
    def test_first_acquire_succeeds(self):
        guard = make_guard(FakeRedis())
        lease = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        assert lease.status == ACQUIRED
        assert lease.lock_key == "lock:chat:t1"
        assert lease.token

    def test_second_acquire_on_same_thread_is_busy(self):
        guard = make_guard(FakeRedis())

        asyncio.run(guard.acquire(thread_id="t1", user_id=1))
        second = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        assert second.status == BUSY

    def test_different_threads_do_not_block_each_other(self):
        guard = make_guard(FakeRedis())

        first = asyncio.run(guard.acquire(thread_id="t1", user_id=1))
        second = asyncio.run(guard.acquire(thread_id="t2", user_id=1))

        assert first.status == ACQUIRED
        assert second.status == ACQUIRED


class TestIdempotency:
    def test_same_client_message_id_is_duplicate(self):
        guard = make_guard(FakeRedis())

        first = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-1")
        )
        guard_released = make_guard(guard._client)
        asyncio.run(guard_released.release(first))

        second = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-1")
        )

        # 即使锁已释放，同一消息id仍应被幂等键挡住
        assert second.status == DUPLICATE

    def test_different_client_message_id_is_not_duplicate(self):
        guard = make_guard(FakeRedis())

        first = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-1")
        )
        asyncio.run(guard.release(first))

        second = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-2")
        )

        assert second.status == ACQUIRED

    def test_duplicate_does_not_create_lock(self):
        client = FakeRedis()
        guard = make_guard(client)

        first = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-1")
        )
        asyncio.run(guard.release(first))
        asyncio.run(guard.acquire(thread_id="t1", user_id=1, client_message_id="m-1"))

        assert "lock:chat:t1" not in client.data


    def test_busy_rolls_back_idempotency_key(self):
        """抢占锁失败时消息并未被受理，重试不能被误判为重复提交"""

        client = FakeRedis()
        guard = make_guard(client)

        first = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-1")
        )
        busy = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-2")
        )
        assert busy.status == BUSY

        asyncio.run(guard.release(first))
        retry = asyncio.run(
            guard.acquire(thread_id="t1", user_id=1, client_message_id="m-2")
        )

        assert retry.status == ACQUIRED


class TestRelease:
    def test_release_frees_thread(self):
        guard = make_guard(FakeRedis())
        lease = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        asyncio.run(guard.release(lease))
        again = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        assert again.status == ACQUIRED

    def test_release_with_wrong_token_keeps_lock(self):
        guard = make_guard(FakeRedis())
        lease = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        from app.core.idempotency import TurnLease

        asyncio.run(
            guard.release(TurnLease(status=ACQUIRED, lock_key="lock:chat:t1", token="other"))
        )
        again = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        assert again.status == BUSY


class TestFailOpen:
    def test_redis_failure_still_allows_turn(self):
        guard = make_guard(FakeRedis(fail=True))

        lease = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        assert lease.status == ACQUIRED
        assert lease.lock_key is None
        # 降级租约没有锁，释放应为空操作且不抛异常
        asyncio.run(guard.release(lease))

    def test_disabled_guard_skips_redis(self):
        client = FakeRedis(fail=True)
        guard = make_guard(client, enabled=False)

        lease = asyncio.run(guard.acquire(thread_id="t1", user_id=1))

        assert lease.status == ACQUIRED
        assert lease.lock_key is None
