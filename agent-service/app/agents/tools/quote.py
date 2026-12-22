"""保费试算工具：回答“多少钱”时使用。

产品名由工具解析为ID，避免模型猜错产品；参数缺失时明确告诉模型缺什么，
由模型向用户追问——不允许模型自行估算或拿产品的最低/最高参考保费顶替。
"""

import json
from decimal import Decimal

from langchain.tools import tool
from pydantic import ValidationError

from app.agents.progress import emit_progress
from app.modules.pricing import PricingService, QuoteParams, RateRepository
from app.modules.pricing.exceptions import QuoteError

# Pydantic 字段名 → 中文，便于把校验错误转成用户能看懂的话
_FIELD_LABELS = {
    "age": "被保人年龄",
    "gender": "性别",
    "coverage_amount": "保额",
    "payment_period": "缴费期限",
    "coverage_period": "保障期限",
    "social_security": "是否有社保",
    "deductible": "免赔额",
    "occupation_class": "职业类别",
}


def _to_decimal(value: float | None) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def _describe_validation_error(exc: ValidationError) -> str:
    """把 Pydantic 错误转成一句可读的提示"""

    problems = []
    for error in exc.errors():
        field = str(error.get("loc", ("",))[0])
        label = _FIELD_LABELS.get(field, field)
        problems.append(f"{label}取值不合法")
    return "参数不合法：" + "；".join(problems) + "。请向用户确认后重试。"


@tool
async def calculate_premium(
    product_name: str,
    age: int | None = None,
    gender: str | None = None,
    coverage_amount: float | None = None,
    payment_period: str | None = None,
    coverage_period: str | None = None,
    social_security: str | None = None,
    deductible: float | None = None,
    occupation_class: str | None = None,
) -> str:
    """试算指定保险产品的年缴保费。

    用户问到保费、多少钱、价格、测算时调用。缺参数时工具会告诉你缺哪些，
    此时应向用户追问，不要自行假设。

    Args:
        product_name: 保险产品名称，填写用户提到的产品全名。
        age: 被保人年龄（周岁）。
        gender: 性别，填写 male 或 female。
        coverage_amount: 保额（元），例如 50 万填 500000。
        payment_period: 缴费期限，如 20年、10年。
        coverage_period: 保障期限，如 终身、保至70岁。
        social_security: 是否有社保，填 yes 或 no。
        deductible: 免赔额（元），如 1 万填 10000。
        occupation_class: 职业类别，如 1类。
    """

    from app.infra.database import AsyncSessionFactory
    from app.modules.product.repository import ProductRepository

    try:
        params = QuoteParams(
            age=age,
            gender=gender,
            coverage_amount=_to_decimal(coverage_amount),
            payment_period=payment_period,
            coverage_period=coverage_period,
            social_security=social_security,
            deductible=_to_decimal(deductible),
            occupation_class=occupation_class,
        )
    except ValidationError as exc:
        return _describe_validation_error(exc)

    async with AsyncSessionFactory() as session:
        product = await ProductRepository(session).find_by_name(product_name)
        if product is None:
            return (
                f"没有找到名为「{product_name}」的保险产品，"
                "请先确认用户询问的产品名称。"
            )

        service = PricingService(RateRepository(session))
        # 参数与产品都确认后、真正按费率表试算时才报告计算进度
        emit_progress("calculation")
        try:
            result = await service.quote(product, params)
        except QuoteError as exc:
            return exc.message

    return json.dumps(result.model_dump(mode="json"), ensure_ascii=False)
