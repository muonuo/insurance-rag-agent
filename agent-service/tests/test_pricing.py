"""保费试算测试：三种报价方式、参数缺失、承保范围与口语化参数归一"""

import asyncio
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.modules.pricing.exceptions import (
    QuoteNotAvailableError,
    QuoteParamsMissingError,
    QuoteUnsupportedError,
)
from app.modules.pricing.schemas import QuoteParams
from app.modules.pricing.service import PricingService


def make_plan(rate_type, required, code="standard", name="标准计划"):
    return SimpleNamespace(
        product_id=1,
        plan_code=code,
        plan_name=name,
        rate_type=rate_type,
        required_params=required,
    )


def make_item(**overrides):
    base = dict(
        age_min=None,
        age_max=None,
        gender="all",
        occupation_class="all",
        social_security="all",
        payment_period=None,
        coverage_period=None,
        coverage_amount=None,
        deductible=None,
        rate_value=None,
        premium=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class FakeRepository:
    def __init__(self, plan, items):
        self.plan = plan
        self.items_ = items

    async def active_plan(self, product_id):
        return self.plan

    async def items(self, product_id, plan_code):
        return self.items_


def quote(product, plan, items, params):
    service = PricingService(FakeRepository(plan, items))
    return asyncio.run(service.quote(product, params))


DALWIN = SimpleNamespace(id=2, name="达尔文12号重大疾病保险")


class TestPer10000:
    """重疾险：费率 × 保额/10000"""

    plan = make_plan(
        "per_10000_sum_assured",
        ["age", "gender", "coverage_amount", "payment_period", "coverage_period"],
    )
    items = [
        make_item(
            age_min=30, age_max=30, gender="female",
            payment_period="20y", coverage_period="lifetime", rate_value=Decimal("78"),
        ),
        make_item(
            age_min=30, age_max=30, gender="male",
            payment_period="20y", coverage_period="lifetime", rate_value=Decimal("86"),
        ),
    ]

    def test_female_50w_returns_3900(self):
        result = quote(
            DALWIN, self.plan, self.items,
            QuoteParams(
                age=30, gender="female", coverage_amount=Decimal("500000"),
                payment_period="20年交", coverage_period="终身",
            ),
        )

        assert result.premium == Decimal("3900.00")
        assert result.rate_type == "per_10000_sum_assured"
        assert "78" in result.basis

    def test_male_rate_differs(self):
        result = quote(
            DALWIN, self.plan, self.items,
            QuoteParams(
                age=30, gender="男", coverage_amount=Decimal("500000"),
                payment_period="20y", coverage_period="lifetime",
            ),
        )

        assert result.premium == Decimal("4300.00")

    def test_missing_params_lists_chinese_labels(self):
        with pytest.raises(QuoteParamsMissingError) as exc:
            quote(DALWIN, self.plan, self.items, QuoteParams(age=30))

        assert "性别" in exc.value.message
        assert "保额" in exc.value.message
        assert "缴费期限" in exc.value.message

    def test_age_out_of_range_is_unsupported(self):
        with pytest.raises(QuoteUnsupportedError):
            quote(
                DALWIN, self.plan, self.items,
                QuoteParams(
                    age=99, gender="female", coverage_amount=Decimal("500000"),
                    payment_period="20y", coverage_period="lifetime",
                ),
            )


class TestAgeBand:
    """百万医疗：按年龄区间命中固定保费"""

    plan = make_plan(
        "age_band_plan_premium",
        ["age", "social_security", "deductible"],
    )
    items = [
        make_item(age_min=0, age_max=30, social_security="yes",
                  coverage_amount=Decimal("1000000"), deductible=Decimal("10000"),
                  premium=Decimal("350")),
        make_item(age_min=31, age_max=50, social_security="yes",
                  coverage_amount=Decimal("1000000"), deductible=Decimal("10000"),
                  premium=Decimal("600")),
    ]
    product = SimpleNamespace(id=6, name="众安尊享e生百万医疗险2026版")

    def test_hits_31_to_50_band(self):
        result = quote(
            self.product, self.plan, self.items,
            QuoteParams(age=45, social_security="有社保", deductible=Decimal("10000")),
        )

        assert result.premium == Decimal("600.00")
        assert "31-50" in result.basis

    def test_no_social_security_has_no_rate(self):
        with pytest.raises(QuoteUnsupportedError):
            quote(
                self.product, self.plan, self.items,
                QuoteParams(age=45, social_security="no", deductible=Decimal("10000")),
            )


class TestFixedPlan:
    """意外险：按保额/职业类别命中固定保费"""

    plan = make_plan("fixed_plan_premium", ["coverage_amount", "occupation_class"])
    items = [
        make_item(occupation_class="1", coverage_amount=Decimal("500000"),
                  premium=Decimal("136")),
    ]
    product = SimpleNamespace(id=10, name="太平洋小蜜蜂6号综合意外险")

    def test_matches_occupation_and_coverage(self):
        result = quote(
            self.product, self.plan, self.items,
            QuoteParams(coverage_amount=Decimal("500000"), occupation_class="1类"),
        )

        assert result.premium == Decimal("136.00")

    def test_higher_occupation_class_is_unsupported(self):
        with pytest.raises(QuoteUnsupportedError):
            quote(
                self.product, self.plan, self.items,
                QuoteParams(coverage_amount=Decimal("500000"), occupation_class="3类"),
            )


class TestNoPlan:
    def test_product_without_plan_is_rejected(self):
        product = SimpleNamespace(id=99, name="某未配置费率的产品")

        with pytest.raises(QuoteNotAvailableError) as exc:
            quote(product, None, [], QuoteParams(age=30))

        assert "暂不支持在线试算" in exc.value.message
