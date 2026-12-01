"""检索上下文的捕获钩子（与具体存储无关的通用埋点）。

生产环境不开启捕获时，`record_contexts()` 是空操作，没有额外开销。
评测脚本或对话服务在调用 Agent 之前用 `capture_contexts()` 开启捕获，
就能拿到工具实际喂给大模型的条款片段。

放在 app.core 而不是 app.rag，是为了让只用埋点的模块（如对话服务）
不必为了一个 contextvar 而导入向量库、在建库连接时就失败。
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_capture_bucket: ContextVar[list[str] | None] = ContextVar(
    "rag_eval_contexts", default=None
)


def record_contexts(contents: list[str]) -> None:
    """记录一次检索命中的条款正文（仅在捕获开启时生效）"""

    bucket = _capture_bucket.get()
    if bucket is not None:
        bucket.extend(contents)


@contextmanager
def capture_contexts() -> Iterator[list[str]]:
    """开启上下文捕获，返回按命中顺序累积的列表；退出后自动关闭"""

    bucket: list[str] = []
    token = _capture_bucket.set(bucket)
    try:
        yield bucket
    finally:
        _capture_bucket.reset(token)
