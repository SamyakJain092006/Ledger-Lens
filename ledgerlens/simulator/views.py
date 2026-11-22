"""Derive the three source views from the truth set and inject reconciliation breaks.

Breaks are chosen as disjoint sets of transactions so each has exactly one label:
* MISSING_IN_BANK / MISSING_IN_MERCHANT / AMOUNT_MISMATCH / DUPLICATE / LATE_SETTLEMENT
  are drawn from purchases; REFUND_UNSETTLED is drawn from refunds.
* txn_id corruption (blank, or an OCR-style garbled character) is applied only to
  clean transactions. It is not a break: a good reconciler should still match them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgerlens.schema import (
    BANK_COLUMNS,
    MERCHANT_COLUMNS,
    NETWORK_COLUMNS,
    BreakType,
    Source,
    TxnType,
)
from ledgerlens.simulator.world import SECONDS_PER_DAY, SimConfig

PURCHASE_BREAKS = [
    BreakType.MISSING_IN_BANK,
    BreakType.MISSING_IN_MERCHANT,
    BreakType.AMOUNT_MISMATCH,
    BreakType.DUPLICATE,
    BreakType.LATE_SETTLEMENT,
]
MERCHANT_CLOCK_SKEW_S = 90  # merchant POS clocks drift up to +/- 90 s


def plan_breaks(cfg: SimConfig, rng, truth: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (break_type, break_view) arrays aligned with truth rows ('' = none)."""
    n = len(truth)
    k = int(round(cfg.break_rate * n))
    break_type = np.full(n, "", dtype=object)
    break_view = np.full(n, "", dtype=object)

    is_refund = (truth["txn_type"] == TxnType.REFUND).to_numpy()
    purchases = rng.permutation(np.flatnonzero(~is_refund))
    for i, bt in enumerate(PURCHASE_BREAKS):
        rows = purchases[i * k : (i + 1) * k]
        break_type[rows] = bt
        if bt == BreakType.DUPLICATE:
            break_view[rows] = rng.choice([Source.MERCHANT.value, Source.BANK.value], size=k)
        elif bt in (
            BreakType.MISSING_IN_BANK,
            BreakType.AMOUNT_MISMATCH,
            BreakType.LATE_SETTLEMENT,
        ):
            break_view[rows] = Source.BANK.value
        else:
            break_view[rows] = Source.MERCHANT.value

    refunds = rng.permutation(np.flatnonzero(is_refund))[:k]
    break_type[refunds] = BreakType.REFUND_UNSETTLED
    break_view[refunds] = Source.BANK.value
    return break_type, break_view


def settle_times(rng, auth_ts: np.ndarray, break_type: np.ndarray) -> pd.array:
    """Settlement happens in a nightly batch at 02:00-03:00 on T+1 (80%) or T+2.
    Late settlements land on T+4..T+9. Never-settled rows get <NA>."""
    n = len(auth_ts)
    lag = np.where(rng.random(n) < 0.8, 1, 2)
    late = break_type == BreakType.LATE_SETTLEMENT
    lag[late] = rng.integers(4, 10, size=late.sum())
    settle = (auth_ts // SECONDS_PER_DAY + lag) * SECONDS_PER_DAY + 7200
    settle = settle + rng.integers(0, 3600, size=n)
    unsettled = np.isin(break_type, [BreakType.MISSING_IN_BANK, BreakType.REFUND_UNSETTLED])
    return pd.arrays.IntegerArray(settle.astype(np.int64), mask=unsettled)


# OCR-style misreads: each digit maps to a distinct look-alike letter. Because the map is
# one-to-one, a garbled id is never a real id and two different ids never garble to the
# same string (no accidental collisions between unrelated transactions).
OCR_MISREAD = str.maketrans("0123456789", "OIZEASGTBP")


def _garble(ids: np.ndarray, rng) -> np.ndarray:
    """Replace one digit of each id with its OCR look-alike letter."""
    if not len(ids):
        return ids
    pos = rng.integers(2, len(ids[0]), size=len(ids))
    return np.array(
        [s[:p] + s[p].translate(OCR_MISREAD) + s[p + 1 :] for s, p in zip(ids, pos, strict=True)],
        dtype=object,
    )


def _corrupt_ids(df: pd.DataFrame, clean_mask: np.ndarray, rate: float, rng) -> np.ndarray:
    """Blank or garble txn_id on a random subset of clean rows. Returns corrupted row positions."""
    candidates = np.flatnonzero(clean_mask)
    k = min(int(round(rate * len(df))), len(candidates))
    rows = rng.choice(candidates, size=k, replace=False)
    blank, garble = rows[: k // 2], rows[k // 2 :]
    ids = df["txn_id"].to_numpy(dtype=object).copy()
    ids[blank] = ""
    ids[garble] = _garble(ids[garble], rng)
    df["txn_id"] = ids
    return rows


def _finish(df: pd.DataFrame, source: Source, sort_col: str, prefix: str, cols: list[str]):
    df = df.sort_values([sort_col, "_truth_row"], kind="stable").reset_index(drop=True)
    ref_col = f"{source.value}_ref"
    df[ref_col] = np.char.add(prefix, np.char.zfill(np.arange(len(df)).astype(str), 9))
    refmap = pd.DataFrame({"source": source.value, "ref": df[ref_col], "txn_id": df["_truth_id"]})
    return df[cols], refmap


def build_views(cfg: SimConfig, rng, truth: pd.DataFrame, break_type, break_view):
    """Return (merchant_df, network_df, bank_df, refmap_df, corrupted: dict[source -> txn_ids])."""
    base = truth.copy()
    base["_truth_row"] = np.arange(len(truth))
    base["_truth_id"] = truth["txn_id"]
    clean = break_type == ""

    def with_duplicates(df: pd.DataFrame, view: Source) -> pd.DataFrame:
        rows = np.flatnonzero((break_type == BreakType.DUPLICATE) & (break_view == view.value))
        return pd.concat([df, base.iloc[rows]], ignore_index=True)

    # Merchant ledger: missing MISSING_IN_MERCHANT rows, POS clock skew, some duplicates.
    m = base[break_type != BreakType.MISSING_IN_MERCHANT].copy()
    m = with_duplicates(m, Source.MERCHANT)
    m["auth_ts"] = m["auth_ts"] + rng.integers(
        -MERCHANT_CLOCK_SKEW_S, MERCHANT_CLOCK_SKEW_S + 1, size=len(m)
    )

    # Network log: complete (the network sees every authorization).
    nw = base.copy()

    # Bank settlement: unsettled rows absent, mismatched amounts, some duplicates.
    unsettled = np.isin(break_type, [BreakType.MISSING_IN_BANK, BreakType.REFUND_UNSETTLED])
    b = base.copy()
    mism = np.flatnonzero(break_type == BreakType.AMOUNT_MISMATCH)
    amt = b["amount_minor"].to_numpy().copy()
    delta = np.maximum(1, np.round(amt[mism] * rng.uniform(0.02, 0.15, size=len(mism))))
    sign = np.where((rng.random(len(mism)) < 0.5) & (amt[mism] - delta > 0), -1, 1)
    amt[mism] = amt[mism] + sign * delta.astype(np.int64)
    b["amount_minor"] = amt
    b = b[~unsettled]
    b = with_duplicates(b, Source.BANK)

    corrupted: dict[str, set[str]] = {}
    out = {}
    refmaps = []
    for df, src, sort_col, prefix, cols in [
        (m, Source.MERCHANT, "auth_ts", "MR", MERCHANT_COLUMNS),
        (nw, Source.NETWORK, "auth_ts", "NW", NETWORK_COLUMNS),
        (b, Source.BANK, "settle_ts", "BK", BANK_COLUMNS),
    ]:
        df = df.reset_index(drop=True)
        is_clean = clean[df["_truth_row"].to_numpy()]
        rows = _corrupt_ids(df, is_clean, cfg.id_corrupt_rate, rng)
        corrupted[src.value] = set(df["_truth_id"].iloc[rows])
        view, refmap = _finish(df, src, sort_col, prefix, cols)
        out[src] = view
        refmaps.append(refmap)

    return (
        out[Source.MERCHANT],
        out[Source.NETWORK],
        out[Source.BANK],
        pd.concat(refmaps, ignore_index=True),
        corrupted,
    )
