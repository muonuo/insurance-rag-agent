"""保费试算：按产品费率方案匹配费率行并计算年缴保费。

三种报价方式：
- per_10000_sum_assured：费率 × 保额/10000（重疾险常见）
- age_band_plan_premium：按年龄区间命中固定保费（百万医疗常见）
- fixed_plan_premium：按保额/职业类别命中固定保费（意外险常见）

参数缺失时返回缺失清单让模型追问，不猜默认值；
参数齐全但没有费率行匹配，说明超出承保范围，也要明确告知。
"""

import re
from decimal import ROUND_HALF_UP, Decimal

from app.modules.product.models import Product

from .exceptions import (
    QuoteNotAvailableError,
    QuoteParamsMissingError,
    QuoteUnsupportedError,
)
from .models import RatePlan, RateTableItem
from .repository import RateRepository
from .schemas import QuoteParams, QuoteResult

PER_10000 = "per_10000_sum_assured"
PER_1000 = "per_1000_sum_assured"
FIXED_TYPES = {"fixed_plan_premium", "age_band_plan_premium", "coverage_amount_matrix"}
SUPPORTED_TYPES = FIXED_TYPES | {PER_10000, PER_1000}

PARAM_LABELS = {
    "age": "被保人年龄",
    "gender": "性别",
    "coverage_amount": "保额",
    "payment_period": "缴费期限",
    "coverage_period": "保障期限",
    "social_security": "是否有社保",
    "deductible": "免赔额",
    "occupation_class": "职业类别",
}

_CENT = Decimal("0.01")
_GENDER_MAP = {"男": "male", "男性": "male", "male": "male",
               "女": "female", "女性": "female", "female": "female"}
_SOCIAL_MAP = {"有": "yes", "是": "yes", "有社保": "yes", "yes": "yes", "true": "yes",
               "无": "no", "否": "no", "无社保": "no", "no": "no", "false": "no"}


def normalize_gender(value: str | None) -> str | None:
    if not value:
        return None
    return _GENDER_MAP.get(value.strip().lower())


def normalize_social_security(value: str | None) -> str | None:
    if not value:
        return None
    return _SOCIAL_MAP.get(value.strip().lower())


def normalize_occupation(value: str | None) -> str | None:
    """'1类' / '一类' / '1' 统一成 '1'；取不到数字返回原值"""

    if not value:
        return None
    match = re.search(r"\d+", value)
    return match.group() if match else value.strip()


def normalize_period(value: str | None) -> str | None:
    """把口语化的期限统一成费率表写法：20年交 / 20y -> 20y，保终身 -> lifetime"""

    if not value:
        return None
    text = value.strip().lower().replace(" ", "")
    if "终身" in text or "lifetime" in text:
        return "lifetime"
    text = text.replace("周岁", "").replace("岁", "").replace("交", "").replace("缴", "")
    text = text.replace("年", "y")
    return text or None


class PricingService:

    def __init__(self, repository: RateRepository):
        self.repository = repository

    async def quote(self, product: Product, params: QuoteParams) -> QuoteResult:
        """按产品与条件试算年缴保费"""

        plan = await self.repository.active_plan(product.id)
        if plan is None or plan.rate_type not in SUPPORTED_TYPES:
            raise QuoteNotAvailableError(
                f"「{product.name}」暂不支持在线试算，建议以投保页面展示的保费为准"
            )

        missing = [
            PARAM_LABELS.get(name, name)
            for name in (plan.required_params or [])
            if getattr(params, name, None) is None
        ]
        if missing:
            raise QuoteParamsMissingError(
                f"试算「{product.name}」还需要以下信息：{'、'.join(missing)}"
            )

        items = await self.repository.items(product.id, plan.plan_code)
        matched = [item for item in items if self._matches(item, params)]
        if not matched:
            raise QuoteUnsupportedError(
                f"按当前条件没有匹配到「{product.name}」的费率，"
                "通常是被保人年龄、职业类别或保额超出承保范围，请核对后重试"
            )

        item = matched[0]
        premium, basis = self._compute(plan, item, params)
        warnings = []
        if len(matched) > 1:
            warnings.append(f"命中 {len(matched)} 条费率，已取年龄区间最靠前的一条")

        return QuoteResult(
            product_id=product.id,
            product_name=product.name,
            plan_code=plan.plan_code,
            plan_name=plan.plan_name,
            rate_type=plan.rate_type,
            premium=premium,
            basis=basis,
            matched=self._describe(item),
            warnings=warnings,
        )

    # ---------- 匹配 ----------

    @staticmethod
    def _matches(item: RateTableItem, params: QuoteParams) -> bool:
        """费率行是否适用于本次条件；None / all 视为通配"""

        if item.age_min is not None:
            if params.age is None:
                return False
            upper = item.age_max if item.age_max is not None else item.age_min
            if not item.age_min <= params.age <= upper:
                return False

        if item.gender not in ("all", "unisex", ""):
            if normalize_gender(params.gender) != item.gender:
                return False

        if item.social_security not in ("all", ""):
            if normalize_social_security(params.social_security) != item.social_security:
                return False

        if item.occupation_class not in ("all", ""):
            if normalize_occupation(params.occupation_class) != item.occupation_class:
                return False

        if item.payment_period:
            if normalize_period(params.payment_period) != normalize_period(item.payment_period):
                return False

        if item.coverage_period:
            if normalize_period(params.coverage_period) != normalize_period(item.coverage_period):
                return False

        if item.coverage_amount is not None and params.coverage_amount is not None:
            if abs(params.coverage_amount - item.coverage_amount) > _CENT:
                return False

        if item.deductible is not None and params.deductible is not None:
            if abs(params.deductible - item.deductible) > _CENT:
                return False

        return True

    # ---------- 计算 ----------

    @staticmethod
    def _compute(
        plan: RatePlan, item: RateTableItem, params: QuoteParams
    ) -> tuple[Decimal, str]:
        if plan.rate_type in (PER_10000, PER_1000):
            if item.rate_value is None or params.coverage_amount is None:
                raise QuoteNotAvailableError("该费率缺少计算所需的保额或费率值")

            unit = Decimal(10000) if plan.rate_type == PER_10000 else Decimal(1000)
            premium = (item.rate_value * params.coverage_amount / unit).quantize(
                _CENT, rounding=ROUND_HALF_UP
            )
            unit_label = "万元" if plan.rate_type == PER_10000 else "千元"
            basis = (
                f"费率 {item.rate_value} 元/{unit_label}保额 × "
                f"保额 {params.coverage_amount.normalize():f} 元 = {premium} 元/年"
            )
            return premium, basis

        if item.premium is None:
            raise QuoteNotAvailableError("该费率缺少固定保费值")
        basis = "按费率表固定保费"
        if item.age_min is not None:
            basis = f"命中 {item.age_min}-{item.age_max} 周岁档，保费 {item.premium} 元/年"
        elif item.coverage_amount is not None:
            basis = f"命中保额 {item.coverage_amount.normalize():f} 元档，保费 {item.premium} 元/年"
        return item.premium.quantize(_CENT), basis

    @staticmethod
    def _describe(item: RateTableItem) -> dict:
        return {
            key: value
            for key, value in {
                "age_min": item.age_min,
                "age_max": item.age_max,
                "gender": item.gender,
                "occupation_class": item.occupation_class,
                "social_security": item.social_security,
                "payment_period": item.payment_period,
                "coverage_period": item.coverage_period,
                "coverage_amount": float(item.coverage_amount) if item.coverage_amount is not None else None,
                "deductible": float(item.deductible) if item.deductible is not None else None,
                "rate_value": float(item.rate_value) if item.rate_value is not None else None,
                "premium": float(item.premium) if item.premium is not None else None,
            }.items()
            if value not in (None, "all", "")
        }
