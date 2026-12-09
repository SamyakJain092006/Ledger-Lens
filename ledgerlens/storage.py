"""Persistence with SQLAlchemy Core: SQLite by default, PostgreSQL via LEDGERLENS_DB_URL."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    insert,
    select,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

recon_runs = Table(
    "recon_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("engine", String(16), nullable=False),
    Column("network_transactions", Integer, nullable=False),
    Column("match_rate_pct", Float, nullable=False),
    Column("total_breaks", Integer, nullable=False),
    Column("amount_at_risk_usd", Float, nullable=False),
    Column("elapsed_ms", Float, nullable=False),
    Column("report", JSON, nullable=False),
)

daily_reports = Table(
    "daily_reports",
    metadata,
    Column("run_id", Integer, ForeignKey("recon_runs.id"), primary_key=True),
    Column("date", String(10), primary_key=True),
    Column("report", JSON, nullable=False),
)

breaks = Table(
    "breaks",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", Integer, ForeignKey("recon_runs.id"), nullable=False),
    Column("date", String(10), nullable=False),
    Column("break_type", String(32), nullable=False),
    Column("source", String(16), nullable=False),
    Column("txn_id", String(64), nullable=False),
    Column("network_ref", String(64), nullable=False),
    Column("merchant_ref", String(64), nullable=False),
    Column("bank_ref", String(64), nullable=False),
    Column("pan_token", String(64), nullable=False),
    Column("merchant_id", String(64), nullable=False),
    Column("txn_type", String(16), nullable=False),
    Column("amount_minor", BigInteger, nullable=False),
    Column("observed_amount_minor", BigInteger, nullable=False),
    Column("currency", String(3), nullable=False),
    Column("auth_ts", BigInteger, nullable=False),
    Column("settle_ts", BigInteger, nullable=False),
    Index("ix_breaks_run_type", "run_id", "break_type"),
    Index("ix_breaks_run_date", "run_id", "date"),
)

scored_txns = Table(
    "scored_transactions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("scored_at", DateTime(timezone=True), nullable=False),
    Column("txn_id", String(64), nullable=True),
    Column("pan_token", String(64), nullable=False),
    Column("merchant_id", String(64), nullable=False),
    Column("mcc", Integer, nullable=False),
    Column("amount_minor", BigInteger, nullable=False),
    Column("currency", String(3), nullable=False),
    Column("auth_ts", BigInteger, nullable=False),
    Column("rule_score", Float, nullable=False),
    Column("ml_probability", Float, nullable=True),
    Column("fraud_score", Float, nullable=False),
    Column("decision", String(16), nullable=False),
    Column("rules_fired", String(128), nullable=False),
    Column("reasons", Text, nullable=False),
    Index("ix_scored_decision", "decision"),
)

BREAK_DB_COLUMNS = [c.name for c in breaks.columns if c.name not in ("id", "run_id")]


class Store:
    def __init__(self, url: str):
        if url.startswith("sqlite:///"):
            path = url.removeprefix("sqlite:///")
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(url, future=True)
        metadata.create_all(self.engine)

    def ping(self) -> bool:
        with self.engine.connect() as c:
            return c.execute(select(1)).scalar() == 1

    # ---- reconciliation ------------------------------------------------------

    def save_run(self, engine: str, report: dict, daily: dict[str, dict], brk: pd.DataFrame,
                 elapsed_ms: float) -> int:  # fmt: skip
        with self.engine.begin() as c:
            run_id = c.execute(
                insert(recon_runs).values(
                    created_at=datetime.now(UTC),
                    engine=engine,
                    network_transactions=report["network_transactions"],
                    match_rate_pct=report["match_rate_pct"],
                    total_breaks=report["total_breaks"],
                    amount_at_risk_usd=report["amount_at_risk_usd"],
                    elapsed_ms=elapsed_ms,
                    report=_jsonable(report),
                )
            ).inserted_primary_key[0]
            if daily:
                c.execute(
                    insert(daily_reports),
                    [
                        {"run_id": run_id, "date": d, "report": _jsonable(r)}
                        for d, r in daily.items()
                    ],
                )
            if len(brk):
                rows = brk.assign(
                    date=pd.to_datetime(brk["auth_ts"] // 86_400 * 86_400, unit="s").dt.strftime(
                        "%Y-%m-%d"
                    )
                )[BREAK_DB_COLUMNS]
                records = rows.to_dict("records")
                for r in records:
                    r["run_id"] = run_id
                for i in range(0, len(records), 5000):
                    c.execute(insert(breaks), records[i : i + 5000])
        return int(run_id)

    def latest_run_id(self) -> int | None:
        with self.engine.connect() as c:
            return c.execute(select(func.max(recon_runs.c.id))).scalar()

    def list_runs(self, limit: int = 20) -> list[dict]:
        cols = [col for col in recon_runs.c if col.name != "report"]
        with self.engine.connect() as c:
            rows = c.execute(select(*cols).order_by(recon_runs.c.id.desc()).limit(limit))
            return [dict(r._mapping) for r in rows]

    def run_report(self, run_id: int) -> dict | None:
        with self.engine.connect() as c:
            return c.execute(select(recon_runs.c.report).where(recon_runs.c.id == run_id)).scalar()

    def daily_report(self, run_id: int, date: str) -> dict | None:
        with self.engine.connect() as c:
            return c.execute(
                select(daily_reports.c.report).where(
                    (daily_reports.c.run_id == run_id) & (daily_reports.c.date == date)
                )
            ).scalar()

    def query_breaks(self, run_id: int, break_type: str | None = None, source: str | None = None,
                     date: str | None = None, limit: int = 100, offset: int = 0
                     ) -> tuple[int, list[dict]]:  # fmt: skip
        cond = breaks.c.run_id == run_id
        if break_type:
            cond &= breaks.c.break_type == break_type
        if source:
            cond &= breaks.c.source == source
        if date:
            cond &= breaks.c.date == date
        with self.engine.connect() as c:
            total = c.execute(select(func.count()).select_from(breaks).where(cond)).scalar()
            rows = c.execute(
                select(breaks).where(cond).order_by(breaks.c.id).limit(limit).offset(offset)
            )
            return int(total), [dict(r._mapping) for r in rows]

    # ---- fraud scoring -----------------------------------------------------------

    def save_scored(self, row: dict) -> int:
        with self.engine.begin() as c:
            return int(
                c.execute(
                    insert(scored_txns).values(scored_at=datetime.now(UTC), **row)
                ).inserted_primary_key[0]
            )

    def save_scored_many(self, rows: list[dict]) -> int:
        now = datetime.now(UTC)
        with self.engine.begin() as c:
            for i in range(0, len(rows), 5000):
                c.execute(insert(scored_txns), [r | {"scored_at": now} for r in rows[i : i + 5000]])
        return len(rows)

    def decision_counts(self) -> dict[str, int]:
        q = select(scored_txns.c.decision, func.count()).group_by(scored_txns.c.decision)
        with self.engine.connect() as c:
            return {d: int(n) for d, n in c.execute(q)}

    def scored(self, decision: str | None = None, limit: int = 100,
               flagged_only: bool = False) -> list[dict]:  # fmt: skip
        q = select(scored_txns).order_by(scored_txns.c.id.desc()).limit(limit)
        if decision:
            q = q.where(scored_txns.c.decision == decision)
        if flagged_only:
            q = q.where(scored_txns.c.decision != "APPROVE")
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(q)]

    def scored_scores(self, limit: int = 50_000) -> list[float]:
        q = select(scored_txns.c.fraud_score).order_by(scored_txns.c.id.desc()).limit(limit)
        with self.engine.connect() as c:
            return [float(x) for x in c.execute(q).scalars()]


def _jsonable(obj):
    """Round-trip through json so numpy scalars become plain Python numbers."""
    return json.loads(json.dumps(obj, default=float))
