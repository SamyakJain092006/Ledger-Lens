"""Daily reconciliation report: match rates, breaks by type, amount at risk."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from ledgerlens.recon.common import ReconResult, Sources
from ledgerlens.schema import BreakType
from ledgerlens.simulator.reference import FX_PER_USD

DAY = 86_400


def amount_at_risk(breaks: pd.DataFrame) -> pd.Series:
    """Money exposed by each break, in minor units of its currency.

    AMOUNT_MISMATCH risks only the difference; everything else risks the full amount
    (a DUPLICATE risks paying it twice, a MISSING_* that it is never collected).
    """
    diff = (breaks["observed_amount_minor"] - breaks["amount_minor"]).abs()
    full = breaks["observed_amount_minor"].abs()
    return diff.where(breaks["break_type"] == BreakType.AMOUNT_MISMATCH.value, full)


def to_usd(minor: pd.Series, currency: pd.Series) -> pd.Series:
    rate = currency.map(FX_PER_USD).fillna(1.0)
    return minor / 100.0 / rate


def _day(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts // DAY * DAY, unit="s").dt.strftime("%Y-%m-%d")


def build_report(sources: Sources, result: ReconResult, date: str | None = None) -> dict:
    """Summarise a reconciliation run. If ``date`` (YYYY-MM-DD) is given, only network
    transactions authorized that day, and the breaks anchored to them, are counted."""
    m = result.matches
    b = result.breaks.copy()
    net_day = _day(sources.network.set_index("network_ref")["auth_ts"])
    b["day"] = _day(b["auth_ts"])
    if date:
        m = m[m["network_ref"].map(net_day) == date]
        b = b[b["day"] == date]

    b["at_risk_minor"] = amount_at_risk(b)
    b["at_risk_usd"] = to_usd(b["at_risk_minor"], b["currency"])

    anchored = set(b.loc[b["network_ref"] != "", "network_ref"])
    fully = (m["merchant_ref"] != "") & (m["bank_ref"] != "") & ~m["network_ref"].isin(anchored)

    by_type = {}
    for bt in BreakType:
        sel = b[b["break_type"] == bt.value]
        by_ccy = (sel.groupby("currency")["at_risk_minor"].sum() / 100).round(2)
        by_type[bt.value] = {
            "count": int(len(sel)),
            "amount_at_risk_usd": round(float(sel["at_risk_usd"].sum()), 2),
            "amount_at_risk_by_currency": {k: float(v) for k, v in by_ccy.items()},
        }

    n = int(len(m))
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "date": date or "ALL",
        "network_transactions": n,
        "fully_reconciled": int(fully.sum()),
        "match_rate_pct": round(100.0 * fully.sum() / n, 3) if n else 0.0,
        "merchant_matching": {
            "exact": int((m["merchant_method"] == "exact").sum()),
            "fuzzy": int((m["merchant_method"] == "fuzzy").sum()),
            "unmatched": int((m["merchant_method"] == "").sum()),
        },
        "bank_matching": {
            "exact": int((m["bank_method"] == "exact").sum()),
            "fuzzy": int((m["bank_method"] == "fuzzy").sum()),
            "unmatched": int((m["bank_method"] == "").sum()),
        },
        "total_breaks": int(len(b)),
        "amount_at_risk_usd": round(float(b["at_risk_usd"].sum()), 2),
        "breaks_by_type": by_type,
    }
    if not date:
        days = sorted(set(net_day))
        per_day = []
        b_by_day = b.groupby("day").size()
        m_day = m["network_ref"].map(net_day)
        f_by_day = fully.groupby(m_day).sum()
        n_by_day = m_day.value_counts()
        for d in days:
            nd = int(n_by_day.get(d, 0))
            per_day.append(
                {
                    "date": d,
                    "network_transactions": nd,
                    "breaks": int(b_by_day.get(d, 0)),
                    "match_rate_pct": round(100.0 * f_by_day.get(d, 0) / nd, 3) if nd else 0.0,
                }
            )
        report["by_day"] = per_day
    return report


def report_markdown(report: dict, evaluation: pd.DataFrame | None = None) -> str:
    lines = [
        f"# Reconciliation report: {report['date']}",
        "",
        f"Generated {report['generated_at']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Network transactions | {report['network_transactions']:,} |",
        f"| Fully reconciled (3-way, no break) | {report['fully_reconciled']:,} |",
        f"| Match rate | {report['match_rate_pct']:.2f}% |",
        f"| Merchant matches (exact / fuzzy / none) | "
        f"{report['merchant_matching']['exact']:,} / {report['merchant_matching']['fuzzy']:,} / "
        f"{report['merchant_matching']['unmatched']:,} |",
        f"| Bank matches (exact / fuzzy / none) | "
        f"{report['bank_matching']['exact']:,} / {report['bank_matching']['fuzzy']:,} / "
        f"{report['bank_matching']['unmatched']:,} |",
        f"| Total breaks | {report['total_breaks']:,} |",
        f"| Amount at risk (USD equiv.) | ${report['amount_at_risk_usd']:,.2f} |",
        "",
        "## Breaks by type",
        "",
        "| Reason code | Count | Amount at risk (USD equiv.) |",
        "|---|---:|---:|",
    ]
    for bt, v in report["breaks_by_type"].items():
        lines.append(f"| `{bt}` | {v['count']:,} | ${v['amount_at_risk_usd']:,.2f} |")
    if evaluation is not None:
        lines += [
            "",
            "## Accuracy vs ground truth",
            "",
            "| Reason code | Injected | Detected | Precision | Recall |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in evaluation.itertuples():
            lines.append(
                f"| `{r.break_type}` | {r.injected:,} | {r.detected:,} | "
                f"{r.precision:.4f} | {r.recall:.4f} |"
            )
    return "\n".join(lines) + "\n"
