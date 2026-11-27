"""Adapter for the C++ reconciliation engine (ledgerlens._core).

Columns go in as lists/numpy arrays; results come back as numpy arrays of row indices,
which are turned into the same DataFrames the pandas engine produces.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgerlens.recon.common import ReconConfig, ReconResult, Sources
from ledgerlens.schema import BREAK_COLUMNS, MATCH_COLUMNS

try:
    from ledgerlens import _core
except ImportError:  # pragma: no cover - exercised only when the module is not built
    _core = None


def available() -> bool:
    return _core is not None


def _require():
    if _core is None:
        raise RuntimeError(
            "C++ engine not built. Run `make build` (or cmake -S . -B build && "
            "cmake --build build) first."
        )
    return _core


def _cols(df: pd.DataFrame, ref: str) -> dict:
    cols = {
        "ref": df[ref].astype(str).tolist(),
        "txn_id": df["txn_id"].astype(str).tolist(),
        "pan_token": df["pan_token"].astype(str).tolist(),
        "merchant_id": df["merchant_id"].astype(str).tolist(),
        "txn_type": df["txn_type"].astype(str).tolist(),
        "amount_minor": df["amount_minor"].to_numpy(dtype=np.int64),
        "auth_ts": df["auth_ts"].to_numpy(dtype=np.int64),
    }
    if "settle_ts" in df:
        cols["settle_ts"] = df["settle_ts"].fillna(-1).to_numpy(dtype=np.int64)
    return cols


def _take(values: np.ndarray, rows: np.ndarray, default):
    out = np.full(len(rows), default, dtype=values.dtype if default != "" else object)
    mask = rows >= 0
    out[mask] = values[rows[mask]]
    return out


def run_core(sources: Sources, cfg: ReconConfig) -> dict:
    core = _require()
    return core.reconcile(
        _cols(sources.merchant, "merchant_ref"),
        _cols(sources.network, "network_ref"),
        _cols(sources.bank, "bank_ref"),
        time_window_s=cfg.time_window_s,
        amount_tol_bps=cfg.amount_tol_bps,
        amount_tol_abs=cfg.amount_tol_abs,
        sla_days=cfg.sla_days,
    )


def reconcile_cpp(sources: Sources, cfg: ReconConfig) -> ReconResult:
    raw = run_core(sources, cfg)
    core = _require()
    m, n, b = sources.merchant, sources.network, sources.bank
    methods = np.array(core.METHODS, dtype=object)

    def refs(df, col):
        return df[col].to_numpy(dtype=object)

    matches = pd.DataFrame(
        {
            "network_ref": _take(refs(n, "network_ref"), raw["network_row"], ""),
            "merchant_ref": _take(refs(m, "merchant_ref"), raw["merchant_row"], ""),
            "merchant_method": methods[raw["merchant_method"]],
            "bank_ref": _take(refs(b, "bank_ref"), raw["bank_row"], ""),
            "bank_method": methods[raw["bank_method"]],
        }
    )[MATCH_COLUMNS]

    br = raw["breaks"]
    nr, mr, bkr = br["network_row"], br["merchant_row"], br["bank_row"]

    def field(col: str, default):
        """Value from the anchor row: network if present, else merchant, else bank."""
        out = np.full(len(nr), default, dtype=object)
        for df, rows in ((b, bkr), (m, mr), (n, nr)):
            mask = rows >= 0
            out[mask] = df[col].to_numpy(dtype=object)[rows[mask]]
        return out

    breaks = pd.DataFrame(
        {
            "break_type": np.array(core.BREAK_TYPES, dtype=object)[br["type"]],
            "source": np.array(core.SOURCES, dtype=object)[br["source"]],
            "txn_id": field("txn_id", ""),
            "network_ref": _take(refs(n, "network_ref"), nr, ""),
            "merchant_ref": _take(refs(m, "merchant_ref"), mr, ""),
            "bank_ref": _take(refs(b, "bank_ref"), bkr, ""),
            "pan_token": field("pan_token", ""),
            "merchant_id": field("merchant_id", ""),
            "txn_type": field("txn_type", ""),
            "amount_minor": br["amount_minor"],
            "observed_amount_minor": br["observed_amount_minor"],
            "currency": field("currency", ""),
            "auth_ts": field("auth_ts", -1).astype(np.int64),
            "settle_ts": _take(b["settle_ts"].fillna(-1).to_numpy(dtype=np.int64), bkr, -1),
        }
    )[BREAK_COLUMNS]
    return ReconResult(matches=matches, breaks=breaks, core_ms=raw["elapsed_ms"]).canonical()
