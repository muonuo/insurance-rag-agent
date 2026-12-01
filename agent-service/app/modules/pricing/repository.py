"""费率数据访问：只读查询报价方案与费率明细"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import RatePlan, RateTableItem


class RateRepository:

    def __init__(self, session: AsyncSession):
        self.session = session

    async def active_plan(self, product_id: int) -> RatePlan | None:
        """取产品的启用报价方案；一个产品目前只有一个 standard 方案"""

        result = await self.session.scalars(
            select(RatePlan)
            .where(
                RatePlan.product_id == product_id,
                RatePlan.status == "active",
            )
            .order_by(RatePlan.plan_code.asc())
            .limit(1)
        )
        return result.first()

    async def items(self, product_id: int, plan_code: str) -> list[RateTableItem]:
        """取该方案下的启用费率明细，按年龄区间升序"""

        result = await self.session.scalars(
            select(RateTableItem)
            .where(
                RateTableItem.product_id == product_id,
                RateTableItem.plan_code == plan_code,
                RateTableItem.status == "active",
            )
            .order_by(
                RateTableItem.age_min.asc().nullsfirst(),
                RateTableItem.age_max.asc().nullsfirst(),
            )
        )
        return list(result.all())
