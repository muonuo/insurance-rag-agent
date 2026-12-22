import json
from contextlib import aclosing
from typing import Annotated, Any, AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from fastapi import APIRouter, Depends, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent, format_sse_event
from app.infra.database import get_session
from app.modules.auth.dependencies import get_current_user_id
from .schema import ChatFeedbackRequest, ChatRequest
from .service import ChatService

router = APIRouter(prefix="/api/v1/chat", tags=["与AI对话接口"])


class _SSEDocResponse(StreamingResponse):
    """只用于 OpenAPI 文档声明 text/event-stream。

    不能把 response_class 写成 EventSourceResponse：FastAPI 的请求处理器
    只要看到该 response_class 就会走「生成器 SSE 编码」分支（fastapi/routing.py），
    与本路由「先 await 校验/拿租约、再返回响应对象」的普通 async 写法冲突，
    会把协程当可迭代对象而报 TypeError。这里用仅带媒体类型的普通子类声明文档，
    实际返回的仍然是 EventSourceResponse。
    """

    media_type = "text/event-stream"


def _encode_event(item: Any) -> bytes:
    """按 FastAPI 生成器分支的同一规则编码单个事件。

    ServerSentEvent 的 data 始终 JSON 序列化（字符串会带引号），raw_data 原样发送，
    comment/id/retry 交给 format_sse_event；普通对象按 data 字段 JSON 编码。
    """

    if isinstance(item, ServerSentEvent):
        if item.raw_data is not None:
            data_str: str | None = item.raw_data
        elif item.data is not None:
            if hasattr(item.data, "model_dump_json"):
                data_str = item.data.model_dump_json()
            else:
                data_str = json.dumps(jsonable_encoder(item.data))
        else:
            data_str = None
        return format_sse_event(
            data_str=data_str,
            event=item.event,
            id=item.id,
            retry=item.retry,
            comment=item.comment,
        )
    return format_sse_event(data_str=json.dumps(jsonable_encoder(item)))


async def _encode_stream(
    events: AsyncIterator[ServerSentEvent],
) -> AsyncIterator[bytes]:
    """把 service 的事件对象编码成 SSE 字节流。

    显式 aclosing：无论正常结束还是客户端断开/取消，都关闭 service.stream_turn，
    让它内部的 finally 归还租约、中止底层 Graph 事件流。
    """

    async with aclosing(events) as source:
        async for event in source:
            yield _encode_event(event)


def get_chat_service(
    request: Request,
    session: AsyncSession = Depends(get_session)
):
    # 1.创建ChatService
    agent = request.app.state.agent
    return ChatService(session, agent)

# SSE 两步走：
# 1.用普通 async 路由而不是 yield 路由：校验失败状态码必须先于 200 响应头返回。
# 2.response_class 只做文档标记；实际返回 EventSourceResponse，事件由 _encode_event 编码。

@router.post("", response_class=_SSEDocResponse)
async def chat(
    request: ChatRequest,
    user_id: Annotated[int, Depends(get_current_user_id)],
    service: ChatService=Depends(get_chat_service)
):
    # 校验（会话归属/并发/幂等）必须在返回响应对象之前完成：
    # SSE 先发送200响应头再迭代生成器，生成器里抛异常客户端只会看到断流，
    # 拿不到 4xx，因此这里把校验提到响应构造之前。
    lease = await service.begin_turn(user_id, request)
    return EventSourceResponse(
        _encode_stream(service.stream_turn(user_id, request, lease)),
        # 与 FastAPI 内置 SSE 分支保持一致的代理/缓存头
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/profile", status_code=204)
async def clear_profile(
    user_id: Annotated[int, Depends(get_current_user_id)],
    service: ChatService = Depends(get_chat_service)
):
    """清除当前用户的长期记忆（画像）；会话历史不受影响"""

    await service.clear_profile(user_id)


@router.post("/feedback", status_code=204)
async def feedback(
    request: ChatFeedbackRequest,
    user_id: Annotated[int, Depends(get_current_user_id)],
    service: ChatService=Depends(get_chat_service)
):
    """用户对AI回复点赞/点踩，写入Langfuse挂在对应trace上"""

    await service.submit_feedback(user_id, request)

