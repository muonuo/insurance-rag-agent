import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.insurance_plan.repository import InsurancePlanRepository
from app.modules.insurance_plan.schemas import InsurancePlanCreate

_IDEMPOTENCY_KEY_VERSION = "v1"


@dataclass(frozen=True)
class PlanSaveResult:
    """方案保存结果；created=False 表示命中幂等键，复用了已保存方案"""

    plan_id: UUID
    created: bool


def build_save_idempotency_key(
    *,
    user_id: int,
    thread_id: str | None,
    tool_call_id: str | None,
    plan: InsurancePlanCreate,
) -> str:
    """为一次方案确认生成稳定的业务幂等键。

    同一轮确认被重试时（断线重放、Redis 幂等键不可用等），thread_id、
    tool_call_id 与方案内容都不变，因此得到同一个键；方案写入模块再配合
    数据库唯一约束，保证数据库里只会有一份方案。输出 sha256 定长十六进制，
    避免 tool_call_id 过长超过列宽。
    """

    canonical_plan = json.dumps(
        plan.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    plan_digest = hashlib.sha256(canonical_plan.encode("utf-8")).hexdigest()
    material = "|".join(
        [
            f"insurance_plan:{_IDEMPOTENCY_KEY_VERSION}",
            str(user_id),
            thread_id or "",
            tool_call_id or "",
            plan_digest,
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class InsurancePlanService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = InsurancePlanRepository(session)

    async def create_plan(
        self,
        user_id: int,
        data: InsurancePlanCreate,
        idempotency_key: str | None = None,
    ) -> UUID:
        result = await self.save_plan(
            user_id=user_id,
            data=data,
            idempotency_key=idempotency_key,
        )
        return result.plan_id

    async def save_plan(
        self,
        user_id: int,
        data: InsurancePlanCreate,
        idempotency_key: str | None = None,
    ) -> PlanSaveResult:
        """保存方案（方案与方案项作为整体提交），按业务幂等键只落一份。

        - 先按键查已有方案：重试时直接复用，不再写入
        - 唯一约束兜底并发：INSERT 冲突后回滚并查出已提交的那份结果返回
        - 其它异常照常回滚抛出，不把失败伪装成成功
        """

        if idempotency_key:
            existing = await self.repository.find_by_idempotency_key(
                user_id, idempotency_key
            )
            if existing is not None:
                return PlanSaveResult(plan_id=existing.id, created=False)

        try:
            plan = await self.repository.create(
                user_id=user_id,
                data=data,
                idempotency_key=idempotency_key,
            )
            await self.session.commit()
            return PlanSaveResult(plan_id=plan.id, created=True)
        except IntegrityError:
            await self.session.rollback()
            if idempotency_key:
                existing = await self.repository.find_by_idempotency_key(
                    user_id, idempotency_key
                )
                if existing is not None:
                    return PlanSaveResult(plan_id=existing.id, created=False)
            raise
        except Exception:
            await self.session.rollback()
            raise

    async def list_plans(self, user_id: int, limit: int = 10) -> list[dict]:
        """查询用户保存过的方案（跨会话），补齐方案项和产品名称

        返回纯 dict（UUID/Decimal/时间原样保留），由调用方做JSON编码。
        """

        # 1.查方案（新的在前）
        plans = await self.repository.list_by_user(user_id, limit)
        if not plans:
            return []

        # 2.批量查方案项
        items = await self.repository.list_items([plan.id for plan in plans])

        # 3.批量查产品名称，避免逐项查询（N+1）
        product_ids = list(dict.fromkeys(item.product_id for item in items))
        products = await self.repository.list_products(product_ids)
        product_names = {product.id: product.name for product in products}

        # 4.按方案归组
        items_by_plan: dict[UUID, list[dict]] = defaultdict(list)
        for item in items:
            items_by_plan[item.plan_id].append(
                {
                    "product_id": item.product_id,
                    "product_name": product_names.get(item.product_id),
                    "priority": item.priority,
                    "recommendation_reason": item.recommendation_reason,
                    "annual_premium_budget": item.annual_premium_budget,
                    "status": item.status,
                }
            )

        return [
            {
                "plan_id": plan.id,
                "plan_name": plan.plan_name,
                "summary": plan.summary,
                "status": plan.status,
                "annual_premium_budget": plan.annual_premium_budget,
                "insured_profile": plan.insured_profile,
                "created_at": plan.created_at,
                "items": items_by_plan.get(plan.id, []),
            }
            for plan in plans
        ]
