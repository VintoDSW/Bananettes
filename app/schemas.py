"""Skema request/respons sesuai Kontrak API v1.2 bagian 5 (Back-end -> AE)."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal, Optional
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ContractVersion = Literal["1"]


class _Base(BaseModel):
    # Field tambahan diabaikan agar Back-end bisa menambah field tanpa memutus AE.
    model_config = ConfigDict(extra="ignore")


# ---------------- /v1/forecast ----------------

class Product(_Base):
    product_id: UUID
    name: str = Field(min_length=1, max_length=100)
    unit_label: str = Field(min_length=1, max_length=20)


class HistoryWindow(_Base):
    start_date: date
    end_date: date
    missing_dates: Literal["omitted"]

    @model_validator(mode="after")
    def _urut(self):
        if self.start_date > self.end_date:
            raise ValueError("history_window.start_date harus <= end_date")
        return self


class HistoryRow(_Base):
    product_id: UUID
    sale_date: date
    quantity_sold: int = Field(ge=0)
    quantity_produced: Optional[int] = Field(default=None, ge=0)
    waste_quantity: Optional[int] = Field(default=None, ge=0)
    total_amount: Decimal = Field(ge=0)

    @field_validator("quantity_sold", "quantity_produced", "waste_quantity", mode="before")
    @classmethod
    def _harus_bulat(cls, v):
        # Kontrak: bilangan bulat. 4 diterima; 4.5, 4.0, "4", dan true ditolak.
        if v is None:
            return v
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("harus bilangan bulat")
        return v


class ForecastRequest(_Base):
    contract_version: ContractVersion
    target_date: date
    timezone: str
    products: list[Product] = Field(min_length=1)
    history_window: HistoryWindow
    history: list[HistoryRow] = Field(min_length=1)

    @field_validator("timezone")
    @classmethod
    def _zona_valid(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"timezone tidak dikenal: {v}") from exc
        return v

    @model_validator(mode="after")
    def _jendela_sebelum_target(self):
        if self.history_window.end_date >= self.target_date:
            raise ValueError("history_window.end_date harus sebelum target_date")
        return self


class ForecastItem(BaseModel):
    product_id: UUID
    predicted_demand: float
    recommended_quantity: int
    predicted_lower: Optional[float] = None
    predicted_upper: Optional[float] = None


class ForecastResponse(BaseModel):
    contract_version: ContractVersion = "1"
    target_date: date
    model_version: str
    recommendation_rule_version: str
    items: list[ForecastItem]


# ---------------- /v1/explanations ----------------

class ExplanationItem(_Base):
    product_name: str = Field(min_length=1, max_length=100)
    unit_label: str = Field(min_length=1, max_length=20)
    recommended_quantity: int = Field(ge=0)
    predicted_demand: float = Field(ge=0, allow_inf_nan=False)


class Recent7(_Base):
    product_name: str = Field(min_length=1)
    avg_sold: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    avg_waste: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


class ExplanationContext(_Base):
    history_start_date: date
    history_end_date: date
    recent_7_days: list[Recent7] = Field(default_factory=list)


class ExplanationRequest(_Base):
    contract_version: ContractVersion
    language: Literal["id"] = "id"
    max_words: int = Field(default=90, ge=20, le=200)
    target_date: date
    items: list[ExplanationItem] = Field(min_length=1)
    context: ExplanationContext


class ExplanationResponse(BaseModel):
    contract_version: ContractVersion = "1"
    explanation: str
    generator: str


# ---------------- /v1/assistant/chat (Tambahan) ----------------

class ChatRequest(_Base):
    contract_version: ContractVersion
    message: str = Field(min_length=1, max_length=1000)
    intent: Optional[Literal["prediction", "sales", "system_guide", "other"]] = None
    context: dict = Field(default_factory=dict)


# ---------------- format error (untuk dokumentasi Swagger) ----------------

class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorBody(BaseModel):
    error: ErrorDetail
