"""真实执行阶段的固定进度事件：只报告开始执行的阶段，不携带任何生成内容。

阶段固定为 processing/retrieval/calculation/review，前端按同一白名单二次校验；
这里不拼接模型文案、工具参数或异常详情。没有Graph运行时（例如直接单测节点）
或写入失败时一律 no-op，不能因为进度上报影响主流程。
"""

from typing import Literal

from langgraph.config import get_stream_writer

ProgressStage = Literal["processing", "retrieval", "calculation", "review"]

PROGRESS_STAGES: frozenset[str] = frozenset(
    {"processing", "retrieval", "calculation", "review"}
)


def emit_progress(stage: ProgressStage) -> None:
    """向自定义事件流写入一个固定阶段；无运行时/写入失败时为 no-op"""

    if stage not in PROGRESS_STAGES:
        return
    try:
        writer = get_stream_writer()
        writer({"type": "progress", "stage": stage})
    except Exception:
        # 进度是纯展示信息：取不到运行时或写失败都不能影响对话
        return
