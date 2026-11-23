"""Reference reconciliation engine in pandas (the baseline the C++ engine must equal).

Algorithm (both engines implement exactly this):

1. Dedupe each source: among rows with a non-empty txn_id, every repeat after the first
   (in ref order) is a DUPLICATE break and takes no further part.
2. Exact match merchant->network and bank->network on txn_id.
3. Fuzzy match the leftovers. Candidates share (pan_token, merchant_id, txn_type), have
   |auth_ts diff| <= time_window_s and |amount diff| <= tolerance(network amount).
   Greedy one-to-one: left rows in ref order each take their best still-free candidate,
   best = smallest |amount diff|, then smallest |time diff|, then smallest network_ref.
4. Classify each network row (the anchor):
     no merchant match            -> MISSING_IN_MERCHANT
     merchant amount differs      -> AMOUNT_MISMATCH (source=merchant)
     no bank match                -> REFUND_UNSETTLED for refunds, else MISSING_IN_BANK
     bank amount differs          -> AMOUNT_MISMATCH (source=bank)
     settle day - auth day > SLA  -> LATE_SETTLEMENT
   Merchant/bank rows matching no network row -> MISSING_IN_NETWORK.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgerlens.recon.common import ReconConfig, ReconResult, Sources
from ledgerlens.schema import BREAK_COLUMNS, MATCH_COLUMNS, BreakType, TxnType

DAY = 86_400
KEY = ["pan_token", "merchant_id", "txn_type"]


def _split_duplicates(df: pd.DataFrame, ref: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(ref, kind="stable")
    dup = (df["txn_id"] != "") & df.duplicated("txn_id", keep="first")
    return df[~dup].reset_index(drop=True), df[dup].reset_index(drop=True)


def _match(left: pd.DataFrame, lref: str, net: pd.DataFrame, cfg: ReconConfig) -> pd.DataFrame:
    """Return DataFrame[lref, network_ref, method] of one-to-one matches."""
    # 1) exact on txn_id
    net_ids = net.loc[net["txn_id"] != "", ["txn_id", "network_ref"]]
    exact = left.loc[left["txn_id"] != "", [lref, "txn_id"]].merge(net_ids, on="txn_id")
    exact = exact[[lref, "network_ref"]].assign(method="exact")

    # 2) fuzzy on the rest
    l_rest = left[~left[lref].isin(exact[lref])]
    n_rest = net[~net["network_ref"].isin(exact["network_ref"])]
    cand = l_rest[[lref, *KEY, "auth_ts", "amount_minor"]].merge(
        n_rest[["network_ref", *KEY, "auth_ts", "amount_minor"]], on=KEY, suffixes=("_l", "_n")
    )
    cand["dt"] = (cand["auth_ts_l"] - cand["auth_ts_n"]).abs()
    cand["da"] = (cand["amount_minor_l"] - cand["amount_minor_n"]).abs()
    ok = (cand["dt"] <= cfg.time_window_s) & (
        cand["da"] <= cfg.amount_tolerance(cand["amount_minor_n"])
    )
    cand = cand[ok].sort_values([lref, "da", "dt", "network_ref"], kind="stable")

    chosen_l, chosen_n, taken = [], [], set()
    last = None
    for lr, nr in zip(cand[lref].to_numpy(), cand["network_ref"].to_numpy(), strict=True):
        if lr == last or nr in taken:
            continue
        chosen_l.append(lr)
        chosen_n.append(nr)
        taken.add(nr)
        last = lr
    fuzzy = pd.DataFrame(
        {lref: pd.Series(chosen_l, dtype=object), "network_ref": pd.Series(chosen_n, dtype=object)}
    ).assign(method="fuzzy")
    return pd.concat([exact, fuzzy], ignore_index=True)


def _breaks_frame(rows: pd.DataFrame, break_type: str, source: str, **overrides) -> pd.DataFrame:
    out = pd.DataFrame(index=rows.index)
    out["break_type"] = break_type
    out["source"] = source
    for c in BREAK_COLUMNS[2:]:
        val = overrides[c] if c in overrides else rows[c]
        # Explicit reindex: assigning a longer Series to an empty frame would adopt its index.
        out[c] = val.reindex(rows.index) if isinstance(val, pd.Series) else val
    return out


def _orphans(rows: pd.DataFrame, source: str, ref: str) -> pd.DataFrame:
    return _breaks_frame(
        rows,
        BreakType.MISSING_IN_NETWORK.value,
        source,
        network_ref="",
        merchant_ref=rows[ref] if ref == "merchant_ref" else "",
        bank_ref=rows[ref] if ref == "bank_ref" else "",
        observed_amount_minor=rows["amount_minor"],
        settle_ts=rows.get("settle_ts", -1),
    )


def _duplicates(rows: pd.DataFrame, source: str, ref: str) -> pd.DataFrame:
    out = _orphans(rows, source, ref)
    out["break_type"] = BreakType.DUPLICATE.value
    return out


def reconcile_py(sources: Sources, cfg: ReconConfig) -> ReconResult:
    merchant, m_dups = _split_duplicates(sources.merchant, "merchant_ref")
    network, n_dups = _split_duplicates(sources.network, "network_ref")
    bank, b_dups = _split_duplicates(sources.bank, "bank_ref")

    mm = _match(merchant, "merchant_ref", network, cfg).rename(
        columns={"method": "merchant_method"}
    )
    bm = _match(bank, "bank_ref", network, cfg).rename(columns={"method": "bank_method"})

    matches = (
        network[["network_ref"]]
        .merge(mm, on="network_ref", how="left")
        .merge(bm, on="network_ref", how="left")
    )[MATCH_COLUMNS]
    for c in MATCH_COLUMNS[1:]:
        col = matches[c].astype(object)
        matches[c] = col.where(col.notna(), "")

    # Attach matched merchant / bank attributes to each network row.
    j = (
        network.merge(matches, on="network_ref")
        .merge(
            merchant[["merchant_ref", "amount_minor"]].rename(columns={"amount_minor": "m_amount"}),
            on="merchant_ref",
            how="left",
        )
        .merge(
            bank[["bank_ref", "amount_minor", "settle_ts"]].rename(
                columns={"amount_minor": "b_amount"}
            ),
            on="bank_ref",
            how="left",
        )
    )
    has_m = j["merchant_ref"] != ""
    has_b = j["bank_ref"] != ""
    j["settle_ts"] = j["settle_ts"].fillna(-1).astype(np.int64)
    m_amt = j["m_amount"].fillna(0).astype(np.int64)
    b_amt = j["b_amount"].fillna(0).astype(np.int64)
    refund = j["txn_type"] == TxnType.REFUND.value
    late = has_b & ((j["settle_ts"] // DAY - j["auth_ts"] // DAY) > cfg.sla_days)

    parts = [
        _breaks_frame(j[~has_m], BreakType.MISSING_IN_MERCHANT, "merchant",
                      observed_amount_minor=j["amount_minor"]),
        _breaks_frame(j[has_m & (m_amt != j["amount_minor"])], BreakType.AMOUNT_MISMATCH,
                      "merchant", observed_amount_minor=m_amt),
        _breaks_frame(j[~has_b & refund], BreakType.REFUND_UNSETTLED, "bank",
                      observed_amount_minor=j["amount_minor"]),
        _breaks_frame(j[~has_b & ~refund], BreakType.MISSING_IN_BANK, "bank",
                      observed_amount_minor=j["amount_minor"]),
        _breaks_frame(j[has_b & (b_amt != j["amount_minor"])], BreakType.AMOUNT_MISMATCH,
                      "bank", observed_amount_minor=b_amt),
        _breaks_frame(j[late], BreakType.LATE_SETTLEMENT, "bank",
                      observed_amount_minor=j["amount_minor"]),
        _orphans(merchant[~merchant["merchant_ref"].isin(mm["merchant_ref"])], "merchant",
                 "merchant_ref"),
        _orphans(bank[~bank["bank_ref"].isin(bm["bank_ref"])], "bank", "bank_ref"),
        _duplicates(m_dups, "merchant", "merchant_ref"),
        _duplicates(b_dups, "bank", "bank_ref"),
        _duplicates(n_dups.assign(settle_ts=-1), "network", "network_ref").assign(
            network_ref=n_dups["network_ref"]
        ),
    ]  # fmt: skip
    nonempty = [p for p in parts if len(p)]
    breaks = (
        pd.concat(nonempty, ignore_index=True)
        if nonempty
        else pd.DataFrame({c: pd.Series(dtype=object) for c in BREAK_COLUMNS})
    )
    breaks["break_type"] = breaks["break_type"].astype(str)
    return ReconResult(matches=matches, breaks=breaks[BREAK_COLUMNS]).canonical()
