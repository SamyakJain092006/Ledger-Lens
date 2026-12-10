"""Request / response models (validated by Pydantic, documented in OpenAPI)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ledgerlens.schema import BreakType


class TransactionIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "txn_id": "TX0000000042",
                "pan_token": "tok_6c01cd50c5cb0cee",
                "merchant_id": "MER000913",
                "mcc": 5411,
                "amount_minor": 245000,
                "currency": "INR",
                "auth_ts": 1793530800,
                "lat": 19.076,
                "lon": 72.8777,
            }
        },
    )

    txn_id: str | None = Field(None, max_length=64)
    pan_token: str = Field(..., min_length=4, max_length=64, description="Card token, never a PAN")
    merchant_id: str = Field(..., min_length=1, max_length=64)
    mcc: int = Field(..., ge=0, le=9999, description="Merchant Category Code (ISO 18245)")
    amount_minor: int = Field(..., gt=0, lt=10**13, description="Amount in minor units (cents)")
    currency: str = Field(..., pattern=r"^[A-Z]{3}$", description="ISO 4217 code")
    auth_ts: int = Field(..., ge=0, description="Authorization time, Unix epoch seconds (UTC)")
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)


class ScoreOut(BaseModel):
    txn_id: str | None
    decision: Literal["APPROVE", "REVIEW", "DECLINE"]
    fraud_score: float = Field(..., description="Final score in [0, 1] (rules + ML)")
    rule_score: float
    ml_probability: float | None = Field(None, description="Gradient boosting probability")
    anomaly_score: float | None = Field(None, description="Isolation Forest anomaly score")
    rules_fired: list[str]
    reasons: list[str]


class MatchingStats(BaseModel):
    exact: int
    fuzzy: int
    unmatched: int


class BreakTypeStats(BaseModel):
    count: int
    amount_at_risk_usd: float
    amount_at_risk_by_currency: dict[str, float]


class ReportOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: str
    network_transactions: int
    fully_reconciled: int
    match_rate_pct: float
    merchant_matching: MatchingStats
    bank_matching: MatchingStats
    total_breaks: int
    amount_at_risk_usd: float
    breaks_by_type: dict[str, BreakTypeStats]


class ReconcileOut(BaseModel):
    run_id: int
    engine: str
    elapsed_ms: float
    report: ReportOut


class BreakOut(BaseModel):
    id: int
    run_id: int
    date: str
    break_type: BreakType
    source: str
    txn_id: str
    network_ref: str
    merchant_ref: str
    bank_ref: str
    pan_token: str
    merchant_id: str
    txn_type: str
    amount_minor: int
    observed_amount_minor: int
    currency: str
    auth_ts: int
    settle_ts: int


class BreaksPage(BaseModel):
    run_id: int
    total: int
    limit: int
    offset: int
    items: list[BreakOut]


class RunOut(BaseModel):
    id: int
    created_at: datetime
    engine: str
    network_transactions: int
    match_rate_pct: float
    total_breaks: int
    amount_at_risk_usd: float
    elapsed_ms: float


class ScoredTxnOut(BaseModel):
    id: int
    scored_at: datetime
    txn_id: str | None
    pan_token: str
    merchant_id: str
    mcc: int
    amount_minor: int
    currency: str
    auth_ts: int
    rule_score: float
    ml_probability: float | None
    fraud_score: float
    decision: str
    rules_fired: str
    reasons: str


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    database: bool
    cpp_engine: bool
    fraud_model: bool
    reconcile_engine: str


class HistogramOut(BaseModel):
    edges: list[float] = Field(..., description="bins + 1 bin edges over [0, 1]")
    counts: list[int]
    threshold: float = Field(..., description="score at or above which a txn is declined")
    total: int
    decisions: dict[str, int]
