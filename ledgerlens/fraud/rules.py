"""Python wrapper around the C++ streaming rule engine (ledgerlens._core.FraudEngine)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgerlens.recon.engine_cpp import _require

RULE_NAMES = ["VELOCITY", "IMPOSSIBLE_TRAVEL", "AMOUNT_SPIKE", "NEW_MCC", "ODD_HOURS"]
FEATURE_COLUMNS = [
    "velocity_count",
    "seconds_since_last",
    "distance_km",
    "speed_kmh",
    "amount_z",
    "amount_ratio",
    "history_len",
    "new_mcc",
    "hour",
]
REQUIRED = ["pan_token", "mcc", "amount_minor", "currency", "auth_ts", "lat", "lon"]


def new_engine(**config):
    """A fresh streaming engine. Config keys mirror ledgerlens::fraud::RuleConfig."""
    return _require().FraudEngine(**config)


def score_frame(df: pd.DataFrame, engine=None, **config) -> pd.DataFrame:
    """Score every row in time order with one engine.

    Ties on auth_ts are broken by network_ref if present (else card, merchant, amount),
    so the result never depends on the input row order.

    Returns a frame aligned with ``df.index`` holding rule features, a ``rule_flags``
    bitmask, one boolean column per rule (``rule_<name>``), ``rule_score``,
    ``rule_flagged`` and human-readable ``reasons``.
    """
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    eng = engine if engine is not None else new_engine(**config)
    tiebreak = (
        ["network_ref"] if "network_ref" in df else ["pan_token", "merchant_id", "amount_minor"]
    )
    tiebreak = [c for c in tiebreak if c in df]
    d = df.sort_values(["auth_ts", *tiebreak], kind="stable")
    raw = eng.score_batch(
        {
            "pan_token": d["pan_token"].astype(str).tolist(),
            "currency": d["currency"].astype(str).tolist(),
            "mcc": d["mcc"].to_numpy(dtype=np.int64),
            "amount_minor": d["amount_minor"].to_numpy(dtype=np.int64),
            "auth_ts": d["auth_ts"].to_numpy(dtype=np.int64),
            "lat": d["lat"].to_numpy(dtype=np.float64),
            "lon": d["lon"].to_numpy(dtype=np.float64),
        }
    )
    out = pd.DataFrame({c: raw[c] for c in FEATURE_COLUMNS}, index=d.index)
    out["new_mcc"] = out["new_mcc"].astype(bool)
    out["rule_flags"] = raw["flags"]
    for i, name in enumerate(RULE_NAMES):
        out[f"rule_{name.lower()}"] = (raw["flags"] & (1 << i)) != 0
    out["rule_score"] = raw["rule_score"]
    out["rule_flagged"] = raw["flagged"].astype(bool)
    out["reasons"] = raw["reasons"]
    return out.loc[df.index]
