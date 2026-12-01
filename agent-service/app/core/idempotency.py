"""对话请求的会话锁与幂等控制。

问题背景：同一 thread_id 的并发请求会各自跑完整轮 Agent 并写 checkpointer，
后写入的状态覆盖先写入，表现为回答串线、引用信息丢失。客户端双击发送、
网络重试都会触发这种情况。

- 会话锁：lock:chat:{thread_id}，SET NX EX，保证同一会话同时只有一轮在跑
- 幂等键：idem:chat:{user_id}:{thread_id}:{client_message_id}，挡住重试导致的重复执行
- 释放锁用 Lua 比对 token，避免误删其他请求持有的锁
- fail-open：Redis 不可用时放行并告警，绝不影响正常对话
- 惰性连接：构造时不连网，首次 acquire 才创建客户端（与 app/rag/cache.py 一致）
"""

import uuid
from dataclasses import dataclass

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# 只有锁的持有者才能删除，避免 A 的锁被 B 释放
_RELEASE_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
end
return 0
"""

# acquire 的三种结果
ACQUIRED = "acquired"
DUPLICATE = "duplicate"
BUSY = "busy"


@dataclass(frozen=True)
class TurnLease:
    """一次对话轮次的租约；status 决定调用方是继续执行还是返回冲突"""

    status: str
    lock_key: str | None = None
    idem_key: str | None = None
    token: str | None = None


class ChatGuard:
    """会话级并发锁 + 请求幂等键；Redis 故障时全部放行"""

    def __init__(
        self,
        url: str,
        lock_ttl: int,
        idempotency_ttl: int,
        enabled: bool = True,
    ):
        self._url = url
        self._lock_ttl = lock_ttl
        self._idempotency_ttl = idempotency_ttl
        self.enabled = enabled
        self._client = None  # 惰性创建

    # ---------- 基础设施 ----------

    def _get_client(self):
        if self._client is None:
            import redis.asyncio as redis

            self._client = redis.Redis.from_url(
                self._url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._client

    # ---------- 获取与释放 ----------

    async def acquire(
        self,
        *,
        thread_id: str,
        user_id: int,
        client_message_id: str | None = None,
    ) -> TurnLease:
        """尝试获取本轮租约。

        顺序：先占幂等键再占会话锁。幂等键只在"这一轮真的被执行"时才保留：
        拿不到会话锁说明本条消息没有被受理，必须回滚，否则用户稍后重试
        会被误判为重复提交而卡住整个幂等窗口。
        """

        if not self.enabled:
            return TurnLease(status=ACQUIRED)

        token = uuid.uuid4().hex
        lock_key = f"lock:chat:{thread_id}"
        idem_key: str | None = None

        try:
            client = self._get_client()

            if client_message_id:
                idem_key = f"idem:chat:{user_id}:{thread_id}:{client_message_id}"
                accepted = await client.set(
                    idem_key, token, nx=True, ex=self._idempotency_ttl
                )
                if not accepted:
                    logger.info(
                        "重复请求已拦截",
                        thread_id=thread_id,
                        user_id=user_id,
                        client_message_id=client_message_id,
                    )
                    return TurnLease(status=DUPLICATE)

            locked = await client.set(lock_key, token, nx=True, ex=self._lock_ttl)
            if not locked:
                # 抢占失败说明本条消息并未被受理，回滚幂等键，
                # 否则用户稍后重试会被误判为重复提交而卡住整个幂等窗口
                if idem_key:
                    await self._compare_delete(idem_key, token)
                logger.warning(
                    "会话正在处理中，拒绝并发请求",
                    thread_id=thread_id,
                    user_id=user_id,
                )
                return TurnLease(status=BUSY)

            return TurnLease(
                status=ACQUIRED, lock_key=lock_key, idem_key=idem_key, token=token
            )
        except Exception as exc:
            # Redis 不可用不能阻断对话：放行并告警
            logger.warning(
                "会话锁不可用，已降级放行",
                thread_id=thread_id,
                error=str(exc)[:120],
            )
            return TurnLease(status=ACQUIRED)

    async def release(
        self, lease: TurnLease, *, rollback_idempotency: bool = False
    ) -> None:
        """释放租约；只删除自己持有的键，任何异常都吞掉

        rollback_idempotency=True 用于「本轮执行失败/被中断」：此时这条消息
        并没有成功处理，回滚幂等键让用户可以立即重试。
        """

        if not lease.token:
            return
        try:
            if rollback_idempotency and lease.idem_key:
                await self._compare_delete(lease.idem_key, lease.token)
            if lease.lock_key:
                await self._compare_delete(lease.lock_key, lease.token)
        except Exception as exc:
            logger.warning(
                "会话锁释放失败（将由TTL自动过期）",
                lock_key=lease.lock_key,
                error=str(exc)[:120],
            )

    async def _compare_delete(self, key: str, token: str) -> int:
        """仅当值等于自己的 token 时才删除，避免误删他人持有的键"""

        return await self._get_client().eval(_RELEASE_SCRIPT, 1, key, token)


def build_chat_guard() -> ChatGuard:
    """按配置构造进程级单例；关闭时 acquire 恒放行"""

    cfg = settings.chat_guard
    return ChatGuard(
        url=cfg.redis_url,
        lock_ttl=cfg.lock_ttl,
        idempotency_ttl=cfg.idempotency_ttl,
        enabled=cfg.enabled,
    )


chat_guard = build_chat_guard()
