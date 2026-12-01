"""费率表相关的只读模型。

表结构由 deploy/postgres/init 建立，这里只做映射：
报价试算只读取费率方案与费率明细，不负责解析 PDF 或写入费率数据。
"""

from decimal import Decimal
from uuid import UUID

from sqlalchemy import BigInteger, Integer, Numeric, String
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.common.models import Base, CreateAtMixin, UpdateAtMixin


class RatePlan(Base, CreateAtMixin, UpdateAtMixin):
    """报价方案：声明某个产品用哪种费率类型、需要哪些参数"""

    __tablename__ = "rate_plans"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    product_id: Mapped[int] = mapped_column(BigInteger)
    plan_code: Mapped[str] = mapped_column(String(80))
    plan_name: Mapped[str] = mapped_column(String(200))
    rate_type: Mapped[str] = mapped_column(String(50))
    currency: Mapped[str] = mapped_column(String(10), default="CNY")
    required_params: Mapped[list[str]] = mapped_column(JSONB, default=list)
    optional_params: Mapped[list[str]] = mapped_column(JSONB, default=list)
    status: Mapped[str] = mapped_column(String(20), default="active")


class RateTableItem(Base, CreateAtMixin):
    """费率明细：一行对应一个可匹配的费率区间/固定保费"""

    __tablename__ = "rate_table_items"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    rate_file_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    product_id: Mapped[int] = mapped_column(BigInteger)
    plan_code: Mapped[str] = mapped_column(String(80))
    rate_type: Mapped[str] = mapped_column(String(50))
    age_min: Mapped[int | None] = mapped_column(Integer)
    age_max: Mapped[int | None] = mapped_column(Integer)
    gender: Mapped[str] = mapped_column(String(20), default="all")
    occupation_class: Mapped[str] = mapped_column(String(20), default="all")
    social_security: Mapped[str] = mapped_column(String(20), default="all")
    payment_period: Mapped[str | None] = mapped_column(String(50))
    coverage_period: Mapped[str | None] = mapped_column(String(50))
    coverage_amount: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    deductible: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    dimensions: Mapped[dict] = mapped_column(JSONB, default=dict)
    rate_value: Mapped[Decimal | None] = mapped_column(Numeric(18, 6))
    premium: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    source_page: Mapped[int | None] = mapped_column(Integer)
    source_table: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), default="active")
