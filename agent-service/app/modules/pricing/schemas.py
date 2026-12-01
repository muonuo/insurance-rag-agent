"""报价请求与结果的数据结构。

参数全部可选：缺哪些由 rate_plans.required_params 决定，
由服务层统一返回缺失清单，让模型去追问用户，而不是猜测默认值。
"""

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field


class QuoteParams(BaseModel):
    """试算参数（用户提供的条件）"""

    age: int | None = Field(default=None, ge=0, le=100, description="被保人年龄")
    gender: str | None = Field(default=None, description="male/female，兼容“男/女”")
    coverage_amount: Decimal | None = Field(
        default=None, gt=0, description="保额（元）"
    )
    payment_period: str | None = Field(default=None, description="缴费期限，如 20年")
    coverage_period: str | None = Field(default=None, description="保障期限，如 终身")
    social_security: str | None = Field(default=None, description="是否有社保")
    deductible: Decimal | None = Field(default=None, ge=0, description="免赔额（元）")
    occupation_class: str | None = Field(default=None, description="职业类别，如 1类")

    def provided(self) -> dict[str, Any]:
        """只保留用户实际给出的条件，用于日志与报价依据"""

        return {
            key: value
            for key, value in self.model_dump().items()
            if value is not None and value != ""
        }


class QuoteResult(BaseModel):
    """一次试算结果"""

    product_id: int
    product_name: str
    plan_code: str
    plan_name: str
    rate_type: str
    premium: Decimal = Field(description="年缴保费（元）")
    basis: str = Field(description="计算依据的可读说明")
    matched: dict[str, Any] = Field(
        default_factory=dict, description="命中的费率行关键字段"
    )
    warnings: list[str] = Field(default_factory=list)
