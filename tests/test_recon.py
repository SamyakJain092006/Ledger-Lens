"""Reconciliation tests: hand-built edge cases + end-to-end precision/recall vs truth."""

import pandas as pd
import pytest

from ledgerlens.cli import main
from ledgerlens.recon import Sources, reconcile
from ledgerlens.recon.evaluate import evaluate, match_accuracy
from ledgerlens.recon.report import amount_at_risk, build_report
from ledgerlens.schema import BANK_COLUMNS, MERCHANT_COLUMNS, NETWORK_COLUMNS
from ledgerlens.simulator import SimConfig, generate

T = 1_793_491_200  # 2026-11-01 00:00 UTC
DAY = 86_400


def txn(i, amount=1000, ts=T + 3600, pan="tok_a", mer="MER000001", kind="PURCHASE"):
    return dict(
        txn_id=f"TX{i:010d}", pan_token=pan, merchant_id=mer, amount_minor=amount,
        currency="USD", txn_type=kind, auth_ts=ts, orig_txn_id="", mcc=5411,
        auth_code="000000", city="New York", lat=40.7, lon=-74.0, settle_ts=ts + DAY,
    )  # fmt: skip


def build(net, mer=None, bank=None):
    """Each arg is a list of txn dicts. mer/bank default to copies of net."""
    mer = net if mer is None else mer
    bank = net if bank is None else bank

    def frame(rows, cols, prefix, ref):
        df = pd.DataFrame(rows, columns=list(txn(0)))
        df[ref] = [f"{prefix}{i:09d}" for i in range(len(df))]
        return df[cols]

    return Sources(
        merchant=frame(mer, MERCHANT_COLUMNS, "MR", "merchant_ref"),
        network=frame(net, NETWORK_COLUMNS, "NW", "network_ref"),
        bank=frame(bank, BANK_COLUMNS, "BK", "bank_ref"),
    )


def break_types(result):
    return sorted(zip(result.breaks["break_type"], result.breaks["source"], strict=True))


from ledgerlens.recon import engine_cpp  # noqa: E402

ENGINES = ["python"] + (["cpp"] if engine_cpp.available() else [])


@pytest.fixture(params=ENGINES)
def engine(request):
    return request.param


# ---- hand-built cases --------------------------------------------------------


def test_clean_three_way_match(engine):
    res = reconcile(build([txn(1), txn(2)]), engine=engine)
    assert res.breaks.empty
    assert (res.matches["merchant_method"] == "exact").all()
    assert (res.matches["bank_method"] == "exact").all()


def test_fuzzy_match_when_id_blank(engine):
    m = txn(1) | {"txn_id": "", "auth_ts": T + 3600 + 60}
    b = txn(1) | {"txn_id": "TX00000O0001"}  # garbled
    res = reconcile(build([txn(1)], [m], [b]), engine=engine)
    assert res.breaks.empty
    assert res.matches.loc[0, "merchant_method"] == "fuzzy"
    assert res.matches.loc[0, "bank_method"] == "fuzzy"


def test_fuzzy_respects_time_window(engine):
    m = txn(1) | {"txn_id": "", "auth_ts": T + 3600 + 121}
    res = reconcile(build([txn(1)], [m]), engine=engine)
    assert break_types(res) == [
        ("MISSING_IN_MERCHANT", "merchant"),
        ("MISSING_IN_NETWORK", "merchant"),
    ]


def test_fuzzy_respects_amount_tolerance(engine):
    within = txn(1) | {"txn_id": "", "amount_minor": 1150}  # 15% < 20%
    beyond = txn(2) | {"txn_id": "", "amount_minor": 1250, "pan_token": "tok_b"}
    res = reconcile(build([txn(1), txn(2, pan="tok_b")], bank=[within, beyond]), engine=engine)
    assert ("AMOUNT_MISMATCH", "bank") in break_types(res)
    assert ("MISSING_IN_BANK", "bank") in break_types(res)
    assert ("MISSING_IN_NETWORK", "bank") in break_types(res)


def test_fuzzy_greedy_prefers_closest_amount_then_time(engine):
    # two network rows for the same card+merchant, both with corrupted ids
    n1 = txn(1, amount=1000, ts=T + 100) | {"txn_id": ""}
    n2 = txn(2, amount=1010, ts=T + 110) | {"txn_id": ""}
    m = [txn(1, amount=1010, ts=T + 100) | {"txn_id": ""}]  # closest amount -> n2
    res = reconcile(build([n1, n2], m, [txn(1, ts=T + 100), txn(2, amount=1010, ts=T + 110)]),
                    engine=engine)  # fmt: skip
    got = res.matches.set_index("network_ref")["merchant_ref"].to_dict()
    assert got == {"NW000000000": "", "NW000000001": "MR000000000"}


def test_amount_mismatch_and_late_settlement(engine):
    b = txn(1) | {"amount_minor": 1080, "settle_ts": T + 3600 + 5 * DAY}
    res = reconcile(build([txn(1)], bank=[b]), engine=engine)
    assert break_types(res) == [("AMOUNT_MISMATCH", "bank"), ("LATE_SETTLEMENT", "bank")]
    mism = res.breaks[res.breaks["break_type"] == "AMOUNT_MISMATCH"].iloc[0]
    assert (mism["amount_minor"], mism["observed_amount_minor"]) == (1000, 1080)


def test_settlement_on_t_plus_2_is_not_late(engine):
    b = txn(1, ts=T + 23 * 3600) | {"settle_ts": T + 2 * DAY + 3 * 3600}
    assert reconcile(build([txn(1, ts=T + 23 * 3600)], bank=[b]), engine=engine).breaks.empty


def test_missing_in_bank_vs_refund_unsettled(engine):
    p, r = txn(1), txn(2, kind="REFUND")
    res = reconcile(build([p, r], bank=[]), engine=engine)
    assert break_types(res) == [("MISSING_IN_BANK", "bank"), ("REFUND_UNSETTLED", "bank")]


def test_missing_in_merchant(engine):
    res = reconcile(build([txn(1), txn(2)], mer=[txn(1)]), engine=engine)
    assert break_types(res) == [("MISSING_IN_MERCHANT", "merchant")]


def test_duplicates_flagged_once_and_not_matched_twice(engine):
    res = reconcile(build([txn(1)], mer=[txn(1), txn(1)], bank=[txn(1), txn(1), txn(1)]),
                    engine=engine)  # fmt: skip
    assert break_types(res) == [("DUPLICATE", "bank")] * 2 + [("DUPLICATE", "merchant")]
    # the first copy (lowest ref) is the one kept and matched
    assert res.matches.loc[0, "merchant_ref"] == "MR000000000"


def test_missing_column_rejected():
    s = build([txn(1)])
    with pytest.raises(ValueError, match="missing columns"):
        Sources(s.merchant.drop(columns=["pan_token"]), s.network, s.bank)


def test_amount_at_risk():
    b = pd.DataFrame(
        {
            "break_type": ["AMOUNT_MISMATCH", "MISSING_IN_BANK"],
            "amount_minor": [1000, 500],
            "observed_amount_minor": [1080, 500],
        }
    )
    assert amount_at_risk(b).tolist() == [80, 500]


# ---- end to end vs ground truth ---------------------------------------------


@pytest.fixture(scope="module")
def sim():
    return generate(SimConfig(n=30_000, seed=11))


def test_end_to_end_precision_recall_is_perfect(sim, engine):
    res = reconcile(Sources(sim.merchant, sim.network, sim.bank), engine=engine)
    ev = evaluate(res, sim.labels, sim.refmap).set_index("break_type")
    assert (ev["recall"] == 1.0).all(), ev
    assert (ev["precision"] == 1.0).all(), ev
    acc = match_accuracy(res, sim.refmap)
    assert (acc["accuracy"] == 1.0).all(), acc
    assert acc.loc[acc["method"] == "fuzzy", "pairs"].sum() > 0.03 * len(sim.truth)


def test_report_counts_are_consistent(sim):
    s = Sources(sim.merchant, sim.network, sim.bank)
    res = reconcile(s)
    rep = build_report(s, res)
    assert rep["total_breaks"] == len(res.breaks)
    assert sum(v["count"] for v in rep["breaks_by_type"].values()) == len(res.breaks)
    assert sum(d["network_transactions"] for d in rep["by_day"]) == len(sim.network)
    day = rep["by_day"][3]["date"]
    one = build_report(s, res, date=day)
    assert one["network_transactions"] == rep["by_day"][3]["network_transactions"]
    assert one["total_breaks"] == rep["by_day"][3]["breaks"]


def test_cli_generate_then_reconcile(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "out"
    assert main(["generate", "--n", "3000", "--seed", "5", "--out", str(data)]) == 0
    assert main(["reconcile", "--data", str(data), "--out", str(out)]) == 0
    text = (out / "report.md").read_text()
    assert "Accuracy vs ground truth" in text
    assert (out / "breaks.csv").exists() and (out / "report.json").exists()
