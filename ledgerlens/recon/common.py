"""Types and IO shared by the Python and C++ reconciliation engines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ledgerlens.schema import (
    BANK_COLUMNS,
    BREAK_COLUMNS,
    MATCH_COLUMNS,
    MERCHANT_COLUMNS,
    NETWORK_COLUMNS,
    SOURCE_FILES,
    Source,
)

STR_COLS = {
    "txn_id": str,
    "pan_token": str,
    "merchant_id": str,
    "orig_txn_id": str,
    "auth_code": str,
    "currency": str,
    "txn_type": str,
    "merchant_ref": str,
    "network_ref": str,
    "bank_ref": str,
    "city": str,
}


INT_RESULT_COLUMNS = {"amount_minor", "observed_amount_minor", "auth_ts", "settle_ts"}


@dataclass(frozen=True)
class ReconConfig:
    """Matching tolerances. Integer-only so Python and C++ give identical results."""

    time_window_s: int = 120  # max |auth_ts difference| for a fuzzy match
    amount_tol_bps: int = 2000  # fuzzy amount tolerance, basis points of network amount (20%)
    amount_tol_abs: int = 100  # ...but at least this many minor units
    sla_days: int = 2  # settlement later than T+sla_days is LATE_SETTLEMENT

    def amount_tolerance(self, amount):
        """Works on ints and on pandas/numpy integer arrays."""
        pct = amount * self.amount_tol_bps // 10_000
        try:
            return pct.clip(lower=self.amount_tol_abs)
        except AttributeError:
            return max(pct, self.amount_tol_abs)


@dataclass
class Sources:
    merchant: pd.DataFrame
    network: pd.DataFrame
    bank: pd.DataFrame

    def __post_init__(self) -> None:
        for name, cols in (
            ("merchant", MERCHANT_COLUMNS),
            ("network", NETWORK_COLUMNS),
            ("bank", BANK_COLUMNS),
        ):
            df = getattr(self, name)
            missing = set(cols) - set(df.columns)
            if missing:
                raise ValueError(f"{name} file is missing columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.network)


@dataclass
class ReconResult:
    matches: pd.DataFrame  # MATCH_COLUMNS, one row per network record kept after dedupe
    breaks: pd.DataFrame  # BREAK_COLUMNS, sorted canonically
    core_ms: float | None = None  # time spent inside the C++ engine, if used

    def canonical(self) -> ReconResult:
        """Deterministic ordering + dtypes, so two engines' outputs can be compared."""
        m = self.matches[MATCH_COLUMNS].sort_values("network_ref", kind="stable")
        b = self.breaks[BREAK_COLUMNS].sort_values(
            ["break_type", "source", "network_ref", "merchant_ref", "bank_ref"], kind="stable"
        )
        for df in (m, b):
            for c in df.columns:
                df[c] = df[c].astype("int64" if c in INT_RESULT_COLUMNS else object)
        return ReconResult(m.reset_index(drop=True), b.reset_index(drop=True), self.core_ms)


def read_source_csv(path_or_buf) -> pd.DataFrame:
    return pd.read_csv(path_or_buf, dtype=STR_COLS, keep_default_na=False, na_values=[])


def load_sources(data_dir: str | Path) -> Sources:
    d = Path(data_dir)
    return Sources(
        merchant=read_source_csv(d / SOURCE_FILES[Source.MERCHANT]),
        network=read_source_csv(d / SOURCE_FILES[Source.NETWORK]),
        bank=read_source_csv(d / SOURCE_FILES[Source.BANK]),
    )
