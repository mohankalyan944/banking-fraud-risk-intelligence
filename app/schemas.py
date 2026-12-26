from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TransactionOut(BaseModel):
    id: int
    transaction_ref: str
    transaction_time: datetime
    amount: float
    currency: str
    merchant_category: str
    channel: str
    customer_token: str

    model_config = ConfigDict(from_attributes=True)


class AssessmentOut(BaseModel):
    id: int
    model_version: str
    score: float
    risk_band: str
    reason_codes: list[str]
    assessed_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ReviewCreate(BaseModel):
    reviewer_id: str = Field(default="demo-analyst", min_length=1, max_length=100)
    outcome: Literal["suspicious", "legitimate", "needs_review"]
    notes: str | None = None


class ReviewOut(BaseModel):
    id: int
    reviewer_id: str
    outcome: str
    notes: str | None
    reviewed_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TransactionListItem(BaseModel):
    id: int
    transaction_ref: str
    transaction_time: datetime
    amount: float
    currency: str
    merchant_category: str
    channel: str
    risk_band: str | None = None
    score: float | None = None
    review_status: str


class TransactionPage(BaseModel):
    page: int
    page_size: int
    items: list[TransactionListItem]


class ImportRejectedRow(BaseModel):
    row: int
    errors: list[str]


class ImportResult(BaseModel):
    accepted: int
    rejected: list[ImportRejectedRow]


class TransactionDetail(BaseModel):
    transaction: TransactionOut
    assessment: AssessmentOut | None = None
    reviews: list[ReviewOut]


class HealthOut(BaseModel):
    status: str
    database: str
    model: str


class AnalyticsSummary(BaseModel):
    total_transactions: int
    assessed_transactions: int
    flagged_count: int
    risk_distribution: dict[str, int]
