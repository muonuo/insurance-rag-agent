from app.core.exceptions import ApplicationError


class ThreadBusyError(ApplicationError):
    """同一会话已有请求在处理：并发执行会互相覆盖checkpointer状态"""

    status_code: int = 409
    code: str = "THREAD_BUSY"
    message: str = "当前会话正在处理上一条消息，请稍候再试"


class DuplicateRequestError(ApplicationError):
    """同一client_message_id在幂等窗口内已受理过"""

    status_code: int = 409
    code: str = "DUPLICATE_REQUEST"
    message: str = "该消息已提交，请勿重复发送"


class FeedbackTargetNotFound(ApplicationError):
    """目标消息不存在或不支持反馈（较早的消息/该轮未产生trace）"""

    status_code: int = 404
    code: str = "FEEDBACK_TARGET_NOT_FOUND"
    message: str = "该消息不支持反馈"


class FeedbackUnavailable(ApplicationError):
    """反馈功能未启用（Langfuse未配置）或上传失败"""

    status_code: int = 503
    code: str = "FEEDBACK_UNAVAILABLE"
    message: str = "反馈功能未启用或暂时不可用"


class MemoryUnavailable(ApplicationError):
    """长期记忆存储未初始化，无法清除画像"""

    status_code: int = 503
    code: str = "MEMORY_UNAVAILABLE"
    message: str = "长期记忆存储暂不可用"
