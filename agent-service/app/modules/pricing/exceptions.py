"""报价领域的业务异常。

message 是给用户看的，服务层会按具体原因（缺哪个参数、年龄不支持等）
在实例上覆写，因此不用拆成很多子类。
"""

from app.core.exceptions import ApplicationError


class QuoteError(ApplicationError):
    """报价异常基类：支持按具体情况覆写展示给用户的 message"""

    status_code: int = 400
    code: str = "QUOTE_ERROR"

    def __init__(self, message: str | None = None):
        super().__init__(message)
        if message:
            self.message = message


class QuoteNotAvailableError(QuoteError):
    """该产品没有可用的费率方案"""

    status_code: int = 400
    code: str = "QUOTE_NOT_AVAILABLE"
    message: str = "该产品暂不支持在线试算"


class QuoteParamsMissingError(QuoteError):
    """缺少费率方案要求的必填参数"""

    status_code: int = 400
    code: str = "QUOTE_PARAMS_MISSING"
    message: str = "试算条件不完整"


class QuoteUnsupportedError(QuoteError):
    """参数齐全但没有任何费率行匹配（年龄/性别/职业/保额不在承保范围）"""

    status_code: int = 400
    code: str = "QUOTE_UNSUPPORTED"
    message: str = "当前条件不在该产品的承保范围内"
