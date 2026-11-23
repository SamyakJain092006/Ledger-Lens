"""Score a reconciliation result against the simulator's ground truth."""

from __future__ import annotations

import pandas as pd

from ledgerlens.recon.common import ReconResult
from ledgerlens.schema import BreakType


def _ref_to_truth(refmap: pd.DataFrame) -> dict[str, str]:
    return dict(zip(refmap["ref"], refmap["txn_id"], strict=True))


def evaluate(result: ReconResult, labels: pd.DataFrame, refmap: pd.DataFrame) -> pd.DataFrame:
    """Precision / recall per break type, measured on true transaction ids.

    A reported break is mapped to a true transaction through the ref of its anchor row
    (network_ref, else merchant_ref, else bank_ref).
    """
    to_truth = _ref_to_truth(refmap)
    b = result.breaks
    anchor = b["network_ref"].where(b["network_ref"] != "", b["merchant_ref"])
    anchor = anchor.where(anchor != "", b["bank_ref"])
    pred = pd.DataFrame({"break_type": b["break_type"], "txn": anchor.map(to_truth)})

    rows = []
    for bt in BreakType:
        p = set(pred.loc[pred["break_type"] == bt, "txn"])
        t = set(labels.loc[labels["break_type"] == bt, "txn_id"])
        tp = len(p & t)
        rows.append(
            {
                "break_type": bt.value,
                "injected": len(t),
                "detected": len(p),
                "true_pos": tp,
                "precision": tp / len(p) if p else (1.0 if not t else 0.0),
                "recall": tp / len(t) if t else 1.0,
            }
        )
    out = pd.DataFrame(rows)
    tot_p, tot_t, tot_tp = out["detected"].sum(), out["injected"].sum(), out["true_pos"].sum()
    out.loc[len(out)] = {
        "break_type": "ALL",
        "injected": tot_t,
        "detected": tot_p,
        "true_pos": tot_tp,
        "precision": tot_tp / tot_p if tot_p else 1.0,
        "recall": tot_tp / tot_t if tot_t else 1.0,
    }
    return out


def match_accuracy(result: ReconResult, refmap: pd.DataFrame) -> pd.DataFrame:
    """For each (side, method): how many matched pairs point at the same true transaction."""
    to_truth = _ref_to_truth(refmap)
    m = result.matches
    net_truth = m["network_ref"].map(to_truth)
    rows = []
    for side in ("merchant", "bank"):
        for method in ("exact", "fuzzy"):
            sel = m[f"{side}_method"] == method
            correct = (m.loc[sel, f"{side}_ref"].map(to_truth) == net_truth[sel]).sum()
            n = int(sel.sum())
            rows.append(
                {
                    "side": side,
                    "method": method,
                    "pairs": n,
                    "correct": int(correct),
                    "accuracy": correct / n if n else 1.0,
                }
            )
    return pd.DataFrame(rows)
