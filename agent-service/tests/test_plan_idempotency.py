"""方案保存幂等：稳定业务键、数据库唯一约束兜底、工具断线重试只保存一次"""

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

import app.agents.tools.plan as plan_tool_module
from app.agents.schemas import InsuranceAgentContext
from app.agents.tools.plan import save_insurance_plan
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import (
    InsurancePlanService,
    PlanSaveResult,
    build_save_idempotency_key,
)


def make_plan(plan_name="家庭保障方案", product_id=1) -> InsurancePlanCreate:
    return InsurancePlanCreate(
        plan_name=plan_name,
        summary="覆盖医疗+重疾",
        insured_profile={"age": 30},
        items=[
            {
                "product_id": product_id,
                "product_name": "百万医疗险",
                "category": "medical",
                "priority": 1,
                "annual_premium_budget": Decimal("3000"),
            }
        ],
    )


class FakeSession:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


class FakeRepository:
    """模拟带唯一约束的方案表：按 (user_id, idempotency_key) 去重"""

    def __init__(self, *, race_plan=None):
        self.by_key: dict[tuple[int, str], SimpleNamespace] = {}
        self.plans: list[SimpleNamespace] = []
        self.create_calls = 0
        # 模拟并发：查询时还没有，INSERT 时另一个事务已提交同键方案
        self.race_plan = race_plan
        self._raced = False

    async def find_by_idempotency_key(self, user_id, idempotency_key):
        return self.by_key.get((user_id, idempotency_key))

    async def create(self, user_id, data, idempotency_key=None):
        self.create_calls += 1
        key = (user_id, idempotency_key)
        if idempotency_key and key in self.by_key:
            raise IntegrityError("INSERT", {}, Exception("duplicate key"))
        if idempotency_key and self.race_plan is not None and not self._raced:
            self._raced = True
            self.by_key[key] = self.race_plan
            raise IntegrityError("INSERT", {}, Exception("duplicate key"))
        plan = SimpleNamespace(id=uuid4(), user_id=user_id, idempotency_key=idempotency_key)
        if idempotency_key:
            self.by_key[key] = plan
        self.plans.append(plan)
        return plan


def make_service(repository, session=None):
    service = InsurancePlanService(session or FakeSession())
    service.repository = repository
    return service


class TestIdempotencyKey:
    def test_same_confirmation_is_stable(self):
        kwargs = dict(
            user_id=7,
            thread_id="thread-1",
            tool_call_id="call-1",
            plan=make_plan(),
        )

        first = build_save_idempotency_key(**kwargs)
        second = build_save_idempotency_key(**kwargs)

        assert first == second
        assert len(first) == 64

    def test_different_confirmation_changes_key(self):
        base = dict(
            user_id=7,
            thread_id="thread-1",
            tool_call_id="call-1",
            plan=make_plan(),
        )
        key = build_save_idempotency_key(**base)

        assert build_save_idempotency_key(**{**base, "tool_call_id": "call-2"}) != key
        assert build_save_idempotency_key(**{**base, "thread_id": "thread-2"}) != key
        assert build_save_idempotency_key(
            **{**base, "plan": make_plan(plan_name="另一个方案")}
        ) != key

    def test_dict_field_order_does_not_change_key(self):
        plan = make_plan().model_copy(
            update={"insured_profile": {"age": 30, "city": "北京"}}
        )
        reordered = plan.model_copy(
            update={"insured_profile": {"city": "北京", "age": 30}}
        )

        assert build_save_idempotency_key(
            user_id=7, thread_id="t", tool_call_id="c", plan=plan
        ) == build_save_idempotency_key(
            user_id=7, thread_id="t", tool_call_id="c", plan=reordered
        )


class TestSavePlanIdempotency:
    def test_retry_reuses_existing_plan(self):
        session = FakeSession()
        repository = FakeRepository()
        service = make_service(repository, session)
        data = make_plan()
        key = build_save_idempotency_key(
            user_id=7, thread_id="t", tool_call_id="c", plan=data
        )

        first = asyncio.run(service.save_plan(7, data, idempotency_key=key))
        second = asyncio.run(service.save_plan(7, data, idempotency_key=key))

        assert first.created is True
        assert second.created is False
        assert second.plan_id == first.plan_id
        # 数据库只写入一次，第二次命中已有方案不再 commit
        assert len(repository.plans) == 1
        assert repository.create_calls == 1
        assert session.commits == 1

    def test_unique_conflict_reuses_committed_plan(self):
        existing = SimpleNamespace(id=uuid4(), user_id=7, idempotency_key="k")
        session = FakeSession()
        repository = FakeRepository(race_plan=existing)
        service = make_service(repository, session)

        result = asyncio.run(
            service.save_plan(7, make_plan(), idempotency_key="k")
        )

        assert result.created is False
        assert result.plan_id == existing.id
        assert session.rollbacks == 1
        assert session.commits == 0

    def test_non_duplicate_integrity_error_reraises(self):
        class FailingRepository(FakeRepository):
            async def create(self, user_id, data, idempotency_key=None):
                raise IntegrityError("INSERT", {}, Exception("other constraint"))

        session = FakeSession()
        service = make_service(FailingRepository(), session)

        with pytest.raises(IntegrityError):
            asyncio.run(service.save_plan(7, make_plan(), idempotency_key="k"))

        assert session.rollbacks == 1
        assert session.commits == 0


class TestSavePlanTool:
    def _runtime(self, tool_call_id="call-1"):
        return SimpleNamespace(
            context=InsuranceAgentContext(user_id=7, thread_id="thread-1"),
            tool_call_id=tool_call_id,
        )

    def test_retry_same_confirmation_passes_same_key_and_reuses(self, monkeypatch):
        monkeypatch.setattr(
            plan_tool_module,
            "interrupt",
            lambda payload: {"action": "approve"},
        )
        captured_keys: list[str] = []
        plan_id = uuid4()

        async def fake_save(user_id, data, idempotency_key):
            captured_keys.append(idempotency_key)
            return PlanSaveResult(
                plan_id=plan_id,
                created=len(captured_keys) == 1,
            )

        monkeypatch.setattr(plan_tool_module, "_save_plan", fake_save)
        plan = make_plan()

        first = asyncio.run(
            save_insurance_plan.coroutine(plan=plan, runtime=self._runtime())
        )
        second = asyncio.run(
            save_insurance_plan.coroutine(plan=plan, runtime=self._runtime())
        )

        # 同一次确认（thread + tool_call_id + 方案）重试：键一致，复用同一方案
        assert captured_keys[0] == captured_keys[1]
        assert first["plan_id"] == second["plan_id"] == str(plan_id)
        assert first["message"] == "保险方案保存成功"
        assert second["message"] == "保险方案已保存，无需重复保存"

    def test_reject_does_not_save(self, monkeypatch):
        monkeypatch.setattr(
            plan_tool_module,
            "interrupt",
            lambda payload: {"action": "reject", "reject_reason": "太贵了"},
        )

        async def fail_save(*args, **kwargs):
            raise AssertionError("用户拒绝时不应保存方案")

        monkeypatch.setattr(plan_tool_module, "_save_plan", fail_save)
        result = asyncio.run(
            save_insurance_plan.coroutine(plan=make_plan(), runtime=self._runtime())
        )
        assert "太贵了" in result["message"]
