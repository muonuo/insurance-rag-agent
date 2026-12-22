"""chat SSE 路由的 HTTP 层回归：真实路由 + 假 service，覆盖 SSE 编码与校验状态码"""

import json
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.sse import ServerSentEvent
from fastapi.testclient import TestClient

from app.core.exceptions import ApplicationError
from app.modules.auth.dependencies import get_current_user_id
from app.modules.chat.exceptions import ThreadBusyError
from app.modules.chat.router import get_chat_service, router
from app.modules.chat_thread.exceptions import ChatThreadNotFound


class FakeService:
    """隔离真实模型/DB/Milvus：只记录路由是否按预期调用与关闭事件流"""

    def __init__(self, begin_error: ApplicationError | None = None):
        self.begin_error = begin_error
        self.begin_called = False
        self.stream_started = False
        self.stream_closed = False

    async def begin_turn(self, user_id, request):
        self.begin_called = True
        if self.begin_error is not None:
            raise self.begin_error
        return object()

    async def stream_turn(self, user_id, request, lease):
        self.stream_started = True
        try:
            yield ServerSentEvent(data={"stage": "retrieval"}, event="progress")
            yield ServerSentEvent(data="您好", event="message")
            yield ServerSentEvent(
                raw_data="raw-keep", event="message", comment="keep-alive"
            )
            yield ServerSentEvent(data="END", event="done")
        finally:
            self.stream_closed = True


def _handle_application_error(request, exc: ApplicationError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.code, "message": exc.message},
    )


def make_app(service: FakeService) -> FastAPI:
    app = FastAPI()
    app.add_exception_handler(ApplicationError, _handle_application_error)
    app.include_router(router)
    app.dependency_overrides[get_current_user_id] = lambda: 7
    app.dependency_overrides[get_chat_service] = lambda: service
    return app


def post_chat(app: FastAPI):
    payload = {"thread_id": str(uuid4()), "message": "你好"}
    with TestClient(app) as client:
        return client.post("/api/v1/chat", json=payload)


def test_streams_encoded_progress_message_done_frames():
    service = FakeService()

    response = post_chat(make_app(service))

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"

    # 逐帧核对线上格式：data 始终 JSON 编码，raw_data 原样，comment 以 ":" 开头
    frames = [frame for frame in response.text.split("\n\n") if frame]
    assert frames == [
        'event: progress\ndata: {"stage": "retrieval"}',
        f"event: message\ndata: {json.dumps('您好')}",
        ': keep-alive\nevent: message\ndata: raw-keep',
        'event: done\ndata: "END"',
    ]

    assert service.begin_called is True
    assert service.stream_started is True
    # 完整消费后 _encode_stream 显式 aclosing，service 的 finally 已归还租约
    assert service.stream_closed is True


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        # 现有 ChatThreadNotFound.status_code 为 400（未见 404），按真实定义断言
        (ChatThreadNotFound(), 400, "CHAT_THREAD_NOT_FOUND"),
        (ThreadBusyError(), 409, "THREAD_BUSY"),
    ],
)
def test_begin_turn_failure_returns_status_without_starting_stream(
    error, expected_status, expected_code
):
    service = FakeService(begin_error=error)

    response = post_chat(make_app(service))

    assert response.status_code == expected_status
    assert response.json()["code"] == expected_code
    assert service.begin_called is True
    assert service.stream_started is False
    assert service.stream_closed is False
