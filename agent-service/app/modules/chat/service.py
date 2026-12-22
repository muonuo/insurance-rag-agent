import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream import CustomTransformer
from langgraph.types import Command
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.memory import session_memory
from app.agents.progress import PROGRESS_STAGES
from app.agents.output_safety import (
    BLOCKED_PLAN_NOTICE,
    EMPTY_ANSWER_NOTICE,
    TURN_FAILED_NOTICE,
    ReviewedAnswer,
    interrupt_value,
    project_interrupt,
    project_payload,
    resolve_turn_answer,
)
from app.agents.schemas import AdditionalInfo, InsuranceAgentContext
from app.core.idempotency import BUSY, DUPLICATE, TurnLease, chat_guard
from app.core.logging import get_logger
from app.core.observability import (
    create_langfuse_handler,
    get_langfuse_client,
    observe_config,
)
from app.evaluation.online_eval import maybe_schedule_eval
from app.modules.chat_thread.exceptions import ChatThreadNotFound
from app.modules.chat_thread.repository import ChatThreadRepository
from app.core.capture import capture_contexts
from app.agents.profile import delete_profile
from .exceptions import (
    DuplicateRequestError,
    FeedbackTargetNotFound,
    FeedbackUnavailable,
    MemoryUnavailable,
    ThreadBusyError,
)
from .schema import ChatFeedbackRequest, ChatRequest

logger = get_logger(__name__)

# 只有内容型工作流的回复才开放用户反馈；固定话术工作流不展示反馈按钮
FEEDBACK_ELIGIBLE_WORKFLOWS = {"recommendation_plan", "claim", "chitchat"}

# 线程上挂着被安全拦截的方案确认时，用它替用户了结：隐藏的方案不能被确认保存
BLOCKED_PLAN_REJECTION = {"action": "reject", "reject_reason": "方案未通过安全审核，已自动取消保存"}


@dataclass
class _RunOutcome:
    """一次Graph调用的收集结果：只留用量、附加信息与中断，不留任何生成文本"""

    ok: bool = False
    refs: list[AdditionalInfo] = field(default_factory=list)
    interrupts: list[Any] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    trace_id: str | None = None


@dataclass
class _TurnStatus:
    """本轮出口状态：决定归还租约时是否回滚幂等键

    - failed：本轮没有成功交付已审核回答（失败提示/凭据失效），不能记作成功
    - retryable：失败但确定没有跑过 Graph（没有业务副作用），可以立即重试
    - effects_possible：Graph 已经开始执行，工具可能有业务副作用

    失败提示本身也是正常结束的 SSE 流，不能只看生成器是否跑完；必须由这里
    显式标记失败，否则 stream_turn 会把失败当成功、保留幂等键，用户按提示
    重试反而被当成重复请求拦下。
    """

    failed: bool = False
    retryable: bool = False
    effects_possible: bool = False
    reason: str = "completed"
    # 本轮最后一条进度阶段：只去掉连续重复；检索→计算→再次检索仍允许更新
    last_progress_stage: str | None = None

    def fail(self, reason: str, *, retryable: bool) -> None:
        self.failed = True
        self.retryable = retryable
        self.reason = reason


class ChatService:

    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.agent = agent
        self.repository = ChatThreadRepository(session)

    async def begin_turn(self, user_id: int, request: ChatRequest) -> TurnLease:
        """响应头发出之前的校验：会话归属 + 并发/幂等。

        必须在返回 EventSourceResponse **之前**调用：SSE 会先发送 200 响应头，
        之后才迭代生成器，此时再抛异常客户端只能看到断流，拿不到 409/404。
        """

        chat_thread = await self.repository.required_owner(user_id, request.thread_id)
        if not chat_thread:
            # 指定会话不属于当前用户
            raise ChatThreadNotFound()

        lease = await chat_guard.acquire(
            thread_id=str(request.thread_id),
            user_id=user_id,
            client_message_id=request.client_message_id,
        )
        if lease.status == DUPLICATE:
            raise DuplicateRequestError()
        if lease.status == BUSY:
            raise ThreadBusyError()
        return lease

    async def stream_turn(
        self,
        user_id: int,
        request: ChatRequest,
        lease: TurnLease,
    ) -> AsyncIterator[ServerSentEvent]:
        """执行本轮对话，并在任何退出路径（含客户端断开）上归还租约

        只有完整、成功跑完才算"已受理"。失败分支（生成失败、读状态失败、
        凭据失效）虽然会正常发完固定提示和 done，但由 _TurnStatus 标记为失败，
        不会被当成成功保留幂等键。

        回滚幂等键只在确定没有业务副作用时发生：轮前失败、Graph 未启动的
        取消/异常可以安全回滚；Graph 已经跑过（工具可能已产生副作用）或本轮
        已经交付回答时保留幂等键，避免用户重试造成重复业务操作。
        """

        status = _TurnStatus()
        completed = False
        events = self._stream_turn(user_id, request, status)
        try:
            async for event in events:
                yield event
            completed = not status.failed
        finally:
            # 客户端断开时显式关闭生成器链（最终会中止底层Graph事件流），
            # 再归还租约：已启动Graph的失败/取消保留幂等键
            try:
                await events.aclose()
            finally:
                rollback = (
                    not completed
                    and not status.effects_possible
                    and (not status.failed or status.retryable)
                )
                await chat_guard.release(lease, rollback_idempotency=rollback)

    async def chat_stream(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> AsyncIterator[ServerSentEvent]:
        """兼容入口：内部完成校验与租约管理（供既有调用方与测试使用）"""

        lease = await self.begin_turn(user_id, request)
        events = self.stream_turn(user_id, request, lease)
        try:
            async for event in events:
                yield event
        finally:
            await events.aclose()

    async def _pending_interrupt(self, config: dict) -> Any | None:
        """返回线程上挂起的中断载荷；没有挂起中断时返回None"""

        snapshot = await self.agent.aget_state(config)
        items = list(getattr(snapshot, "interrupts", None) or [])
        if not items:
            for task in getattr(snapshot, "tasks", None) or ():
                items = list(getattr(task, "interrupts", None) or [])
                if items:
                    break
        return interrupt_value(items[0]) if items else None

    async def _execute(
        self,
        graph_input: Any,
        config: dict,
        *,
        user_id: int,
        thread_id: str,
        turn_id: str,
        outcome: _RunOutcome,
        handler: Any | None = None,
        status: _TurnStatus | None = None,
    ) -> AsyncIterator[ServerSentEvent]:
        """跑一次Graph调用：收集用量/附加信息/中断，实时转发白名单进度

        事件流里的token、工具前置文本、工具参数一律不出口；进度只发送固定的
        stage 字段（未知阶段与额外字段都被丢弃）。最终回答在调用结束后从
        checkpoint读取并校验审核凭据。任何异常只记为失败，不带出异常原文。
        生成器被提前关闭时，finally 会中止底层事件流。
        """

        # Graph 一旦开始执行，工具就可能已产生业务副作用：此时失败/取消都不能
        # 无条件回滚幂等键，否则用户重试会重复执行工具
        if status is not None:
            status.effects_possible = True

        stream: Any = None
        try:
            stream = await self.agent.astream_events(
                graph_input,
                config,
                context=InsuranceAgentContext(
                    user_id=user_id, thread_id=thread_id, turn_id=turn_id
                ),
                version="v3",
                transformers=[CustomTransformer],
            )
            async for event in stream:
                method = event.get("method")
                data = (event.get("params") or {}).get("data")
                if method == "messages" and isinstance(data, (list, tuple)) and data:
                    # 消息结束事件携带token用量，逐条累加（一轮可能含多次LLM调用）
                    item = data[0]
                    if isinstance(item, dict) and item.get("event") == "message-finish":
                        usage = item.get("usage") or {}
                        outcome.usage["input_tokens"] += usage.get("input_tokens") or 0
                        outcome.usage["output_tokens"] += usage.get("output_tokens") or 0
                elif method == "custom" and isinstance(data, dict):
                    kind = data.get("type")
                    if kind == "additional_info":
                        outcome.refs.append(data.get("data"))
                    elif kind == "progress":
                        stage = data.get("stage")
                        # 只认白名单阶段；额外字段一律不转发
                        if isinstance(stage, str) and stage in PROGRESS_STAGES:
                            if status is not None:
                                if status.last_progress_stage == stage:
                                    continue
                                status.last_progress_stage = stage
                            yield ServerSentEvent(
                                data={"stage": stage}, event="progress"
                            )
                # 只取第一个非空trace_id：根run先出现，避免被子图run覆盖
                if outcome.trace_id is None and handler is not None:
                    outcome.trace_id = getattr(handler, "last_trace_id", None)
            outcome.interrupts = list(await stream.interrupts())
            outcome.ok = True
        except Exception as exc:
            logger.exception("对话轮生成失败，已关闭出口", error_type=type(exc).__name__)
            outcome.ok = False
        finally:
            # v3事件流建议显式收尾：出错/被提前关闭时释放底层图迭代器（正常结束后为空操作）
            abort = getattr(stream, "abort", None)
            if abort is not None:
                try:
                    await abort()
                except Exception:
                    pass
        # 流结束兜底（例如handler在首个事件之后才写入trace_id）
        if outcome.trace_id is None and handler is not None:
            outcome.trace_id = getattr(handler, "last_trace_id", None)

    async def _stream_turn(
        self,
        user_id: int,
        request: ChatRequest,
        status: _TurnStatus,
    ) -> AsyncIterator[ServerSentEvent]:
        """执行一轮对话：整轮缓冲，审核通过后只发送一条最终回答

        出口规则（关闭优先）：
        - 最终回答只取checkpoint里经安全节点审核的那条消息，且审核凭据必须绑定本轮
        - 生成、读状态、审核任一环节出错：只发固定失败提示，不发任何生成内容，
          并把 status 标记为失败（避免被当成成功保留幂等键）
        - 本轮没有生成正文：发固定空回复提示，不回放历史
        - 本轮有正文但审核凭据缺失/失效：按失败处理，不能伪装成空回复
        - 中断轮（如方案确认）：不下发回答文本；卡片与引用都先做安全投影，
          高危方案不展示可操作卡片，改发固定安全提示
        固定提示不是对话状态的一部分，刷新历史后不保留。
        """

        turn_started = time.perf_counter()
        thread_id = str(request.thread_id)
        # 本轮随机标识：安全节点把它写进审核凭据，只认本轮签发的凭据
        turn_id = uuid.uuid4().hex

        def _log_fields(outcome_name: str, **extra: Any) -> dict[str, Any]:
            return {
                "thread_id": thread_id,
                "user_id": user_id,
                "mode": "decision" if request.decision else "message",
                "duration_ms": round((time.perf_counter() - turn_started) * 1000, 1),
                "outcome": outcome_name,
                **extra,
            }

        def _failed() -> list[ServerSentEvent]:
            return [
                ServerSentEvent(data=TURN_FAILED_NOTICE, event="message"),
                ServerSentEvent(data="END", event="done"),
            ]

        # handler按轮创建：last_trace_id会被后续run覆盖，全局单例在并发对话下会串线
        langfuse_handler: Any | None = create_langfuse_handler()
        config: dict[str, Any] = {
            "configurable": {"thread_id": request.thread_id},
            **observe_config(user_id, request.thread_id, handler=langfuse_handler),
        }
        read_config = {"configurable": {"thread_id": request.thread_id}}

        # 1.有线程上挂着被拦截的方案确认时，它不能被确认保存：确认请求一律按"拒绝"了结；
        #   新消息到达时先替用户拒绝了结它，避免这次调用丢弃挂起任务并留下悬空的工具调用
        blocked_pending = False
        try:
            pending = await self._pending_interrupt(read_config)
            blocked_pending = pending is not None and project_interrupt(pending)[1]
        except Exception:
            logger.exception("读取挂起中断失败，本轮关闭出口")
            # Graph 尚未启动，没有业务副作用：可以安全回滚幂等键让用户重试
            status.fail("pending_state_read_failed", retryable=True)
            for event in _failed():
                yield event
            return

        # 捕获检索上下文必须包住事件流的创建和消费，否则工具里record_contexts是空操作
        def execution(graph_input: Any, outcome: _RunOutcome, handler: Any | None = None):
            return self._execute(
                graph_input,
                config,
                user_id=user_id,
                thread_id=thread_id,
                turn_id=turn_id,
                outcome=outcome,
                handler=handler,
                status=status,
            )

        outcome = _RunOutcome()
        with capture_contexts() as captured_contexts:
            if blocked_pending:
                # 显式关闭本次事件流，客户端断开时也能中止底层Graph并走到后面的租约释放
                async with aclosing(
                    execution(Command(resume=BLOCKED_PLAN_REJECTION), outcome)
                ) as progress_events:
                    async for event in progress_events:
                        yield event
            if not blocked_pending or outcome.ok:
                if request.decision:
                    # 被拦截方案的确认请求已按"拒绝"了结，上面那次调用的回答就是本轮回答
                    if not blocked_pending:
                        outcome = _RunOutcome()
                        async with aclosing(
                            execution(
                                Command(resume=request.decision),
                                outcome,
                                langfuse_handler,
                            )
                        ) as progress_events:
                            async for event in progress_events:
                                yield event
                    else:
                        outcome.trace_id = getattr(langfuse_handler, "last_trace_id", None)
                else:
                    outcome = _RunOutcome()
                    async with aclosing(
                        execution(
                            {"messages": [HumanMessage(request.message)]},
                            outcome,
                            langfuse_handler,
                        )
                    ) as progress_events:
                        async for event in progress_events:
                            yield event
        # with退出后列表仍可用（capture_contexts只重置ContextVar，不清理bucket）
        contexts = list(dict.fromkeys(captured_contexts))

        if not outcome.ok:
            # Graph 已经开始执行：工具可能已产生副作用，保留幂等键，失败不当成功
            status.fail("generation_failed", retryable=False)
            logger.warning(
                "对话轮结束",
                **_log_fields(
                    "failed",
                    refs=len(outcome.refs),
                    contexts=len(contexts),
                    failure_reason=status.reason,
                    retryable=status.retryable,
                    **outcome.usage,
                ),
            )
            for event in _failed():
                yield event
            return

        # 2.读取本轮结束后的状态：最终回答、路由结果都以checkpoint为准
        try:
            values: dict[str, Any] = (await self.agent.aget_state(read_config)).values or {}
        except Exception:
            logger.exception("读取本轮状态失败，本轮关闭出口")
            # Graph 已跑完：回答可能已生成、工具可能已执行，不能安全重试同一请求
            status.fail("state_read_failed", retryable=False)
            for event in _failed():
                yield event
            return

        active_workflow = values.get("active_workflow")
        route_reason = values.get("route_reason")
        interrupts = outcome.interrupts
        refs = outcome.refs
        turn_trace_id = outcome.trace_id
        reviewed: ReviewedAnswer | None = None
        notice: str | None = None
        answer_state = "interrupt"
        state_update: dict = {}
        trace_linked = False

        if interrupts:
            # 3.中断轮：本轮没有经过安全节点的最终回答，不下发任何回答文本。
            # 引用必须先于中断下发——前端收到中断后会移除空的助手消息
            for ref in refs:
                if isinstance(ref, dict):
                    yield ServerSentEvent(data=project_payload(ref), event="additional_info")
            payload, blocked = project_interrupt(interrupt_value(interrupts[0]))
            if blocked:
                # 高危方案：不改写成"看起来合规"的方案让用户确认，也不给可操作卡片
                notice = BLOCKED_PLAN_NOTICE
                yield ServerSentEvent(data=notice, event="message")
            elif payload is None:
                notice = EMPTY_ANSWER_NOTICE
                yield ServerSentEvent(data=notice, event="message")
            else:
                yield ServerSentEvent(data=payload, event="interrupt")
        else:
            # 4.普通轮：只发送凭据校验通过的这一条；空生成不回放历史，
            #   有正文但凭据缺失/失效则按失败关闭出口，不能伪装成空回复
            reviewed, answer_state = resolve_turn_answer(values, turn_id)
            if answer_state == "ok":
                yield ServerSentEvent(data=reviewed.text, event="message")
            elif answer_state == "empty":
                notice = EMPTY_ANSWER_NOTICE
                yield ServerSentEvent(data=notice, event="message")
            else:
                notice = TURN_FAILED_NOTICE
                status.fail("audit_invalid", retryable=False)
                yield ServerSentEvent(data=notice, event="message")
            if answer_state != "invalid":
                for ref in refs:
                    if isinstance(ref, dict):
                        yield ServerSentEvent(
                            data=project_payload(ref), event="additional_info"
                        )

        answer_text = reviewed.text if reviewed is not None else ""

        # 5.把引用信息与trace映射写入State：引用供历史恢复，trace映射供用户反馈定位
        # 注意：中断期间调用aupdate_state会清除待处理的interrupt，
        # 导致刷新后确认卡片丢失，因此有中断时跳过写入，优先保中断。
        if reviewed is not None:
            last_ref = next((ref for ref in reversed(refs) if isinstance(ref, dict)), None)
            if turn_trace_id:
                state_update["trace_ids"] = {reviewed.message_id: turn_trace_id}
            if last_ref is not None:
                state_update["additional_info"] = {
                    reviewed.message_id: project_payload(last_ref)
                }
            if state_update:
                try:
                    await self.agent.aupdate_state(config, state_update)
                    trace_linked = bool(turn_trace_id)
                except Exception:
                    # 写不进映射只影响反馈定位与历史引用，不影响已审核的回答
                    logger.exception("写入引用与trace映射失败，本轮不开放反馈")

        if interrupts:
            result = "blocked_interrupt" if notice else "interrupt"
        elif reviewed is None:
            result = "empty" if answer_state == "empty" else "failed"
        else:
            result = reviewed.verdict
        logger.info(
            "对话轮完成",
            **_log_fields(
                result,
                refs=len(refs),
                contexts=len(contexts),
                interrupts=len(interrupts),
                answer_chars=len(answer_text),
                route_intent=active_workflow,
                route_reason=route_reason,
                state_written=bool(state_update),
                failure_reason=status.reason if status.failed else None,
                retryable=status.retryable if status.failed else None,
                **outcome.usage,
            ),
        )

        # 高危替换后的固定提示不是模型的回答：不进记忆、不参与评测、不开放反馈
        answer_ready = reviewed is not None and reviewed.verdict != "replaced"
        if answer_ready:
            # 6. 在线RAG评测：只做守卫判断并投递后台任务，微秒级，不阻塞done事件。
            #    只用本轮已审核的回答；失败/空回复/被拦截的轮次不参与
            try:
                maybe_schedule_eval(
                    user_input=request.message,
                    answer=answer_text,
                    contexts=contexts,
                    trace_id=turn_trace_id,
                    user_id=user_id,
                    thread_id=thread_id,
                    has_interrupt=blocked_pending,
                    is_decision=bool(request.decision),
                    route_intent=active_workflow,
                    route_reason=route_reason,
                )
            except Exception:
                # 双保险：调度函数自身异常也绝不影响对话
                logger.exception("在线评测调度失败，已忽略")

            # 7. 会话短期记忆：把本轮问答追加进 Redis 窗口（无回答时跳过）
            user_text = request.message or "（用户确认方案）"
            try:
                await session_memory.append_turn(thread_id, user_text, answer_text)
            except Exception:
                # 记忆缓存失败不影响对话
                logger.exception("会话记忆追加失败，已忽略")

            # 8.下发本轮AI消息id：前端反馈(👍/👎)时带上它来定位消息
            # 需同时满足：有已审核回答、有trace且映射写入成功、且是内容型工作流。
            # 固定话术（寒暄固定回复/human_handoff/fallback）不开放反馈，
            # 不发meta让前端不渲染按钮，避免点击后404或无意义反馈。
            if trace_linked and active_workflow in FEEDBACK_ELIGIBLE_WORKFLOWS:
                yield ServerSentEvent(
                    data={"message_id": reviewed.message_id}, event="meta"
                )

        # 9.返回结束标识
        yield ServerSentEvent(data="END", event="done")

    async def clear_profile(self, user_id: int) -> bool:
        """清除当前用户的长期记忆（画像），不影响任何会话历史"""

        store = getattr(self.agent, "store", None)
        if store is None:
            raise MemoryUnavailable()
        deleted = await delete_profile(store, user_id)
        logger.info("用户画像已清除", user_id=user_id, existed=deleted)
        return deleted

    async def submit_feedback(
        self,
        user_id: int,
        request: ChatFeedbackRequest,
        client: Any | None = None,
    ) -> None:
        """把用户对某条AI回复的👍/👎写成Langfuse分数，挂到该轮trace"""

        # 1.校验会话归属
        chat_thread = await self.repository.required_owner(user_id, request.thread_id)
        if not chat_thread:
            raise ChatThreadNotFound()

        # 2.从会话State取该消息对应的trace_id（没有映射的是本功能上线前的旧消息）
        snapshot = await self.agent.aget_state(
            {"configurable": {"thread_id": request.thread_id}}
        )
        trace_id = (snapshot.values.get("trace_ids") or {}).get(request.message_id)
        if not trace_id:
            raise FeedbackTargetNotFound()

        # 3.写分数（BOOLEAN：1=满意 0=不满意）并立即冲刷，看板即时可见
        if client is None:
            client = get_langfuse_client()
            if client is None:
                raise FeedbackUnavailable()
        try:
            client.create_score(
                name="user_feedback",
                value=1.0 if request.rating == "up" else 0.0,
                trace_id=trace_id,
                data_type="BOOLEAN",
                comment=request.comment,
            )
            client.flush()
        except Exception:
            logger.exception(
                "用户反馈上传失败",
                thread_id=str(request.thread_id),
                message_id=request.message_id,
            )
            raise FeedbackUnavailable()
