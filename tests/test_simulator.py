import numpy as np
import pandas as pd
import pytest

from ledgerlens.cli import main
from ledgerlens.schema import (
    BANK_COLUMNS,
    INJECTED_BREAKS,
    MERCHANT_COLUMNS,
    NETWORK_COLUMNS,
    SETTLEMENT_SLA_DAYS,
    BreakType,
    FraudType,
    TxnType,
)
from ledgerlens.simulator import SimConfig, generate, load_outputs, write_outputs
from ledgerlens.simulator.reference import haversine_km

N = 20_000
DAY = 86_400


@pytest.fixture(scope="module")
def sim():
    return generate(SimConfig(n=N, seed=7))


@pytest.fixture(scope="module")
def lab(sim):
    return sim.labels.set_index("txn_id")


def ids_with(lab, break_type):
    return set(lab.index[lab["break_type"] == break_type])


def truth_ids_in(sim, source):
    return sim.refmap.loc[sim.refmap["source"] == source, "txn_id"]


# ---- shape & reproducibility ---------------------------------------------


def test_sizes_and_columns(sim):
    assert len(sim.truth) == N
    assert list(sim.merchant.columns) == MERCHANT_COLUMNS
    assert list(sim.network.columns) == NETWORK_COLUMNS
    assert list(sim.bank.columns) == BANK_COLUMNS
    assert sim.truth["txn_id"].is_unique
    assert (sim.truth["amount_minor"] > 0).all()
    assert sim.truth["amount_minor"].dtype == np.int64


def test_same_seed_is_identical_and_different_seed_differs():
    a = generate(SimConfig(n=2_000, seed=1))
    b = generate(SimConfig(n=2_000, seed=1))
    c = generate(SimConfig(n=2_000, seed=2))
    for x, y in [(a.truth, b.truth), (a.bank, b.bank), (a.labels, b.labels)]:
        pd.testing.assert_frame_equal(x, y)
    assert not a.truth["amount_minor"].equals(c.truth["amount_minor"])


def test_refmap_covers_every_view_row(sim):
    for src, view in [("merchant", sim.merchant), ("network", sim.network), ("bank", sim.bank)]:
        assert (sim.refmap["source"] == src).sum() == len(view)


def test_refunds_reference_a_prior_purchase_on_same_card_and_merchant(sim):
    t = sim.truth.set_index("txn_id")
    refunds = t[t["txn_type"] == TxnType.REFUND]
    assert len(refunds) == round(N * 0.03)
    orig = t.loc[refunds["orig_txn_id"]]
    assert (orig["txn_type"].to_numpy() == TxnType.PURCHASE).all()
    assert (orig["pan_token"].to_numpy() == refunds["pan_token"].to_numpy()).all()
    assert (orig["merchant_id"].to_numpy() == refunds["merchant_id"].to_numpy()).all()
    assert (refunds["amount_minor"].to_numpy() <= orig["amount_minor"].to_numpy()).all()
    assert (refunds["auth_ts"].to_numpy() > orig["auth_ts"].to_numpy()).all()


# ---- injected breaks --------------------------------------------------------


@pytest.mark.parametrize("bt", INJECTED_BREAKS)
def test_each_break_type_injected_at_configured_rate(lab, bt):
    assert (lab["break_type"] == bt).sum() == round(N * 0.015)


def test_breaks_are_disjoint_and_have_one_label(lab):
    assert lab.index.is_unique


def test_missing_in_bank(sim, lab):
    ids = ids_with(lab, BreakType.MISSING_IN_BANK)
    assert ids.isdisjoint(truth_ids_in(sim, "bank"))
    assert ids <= set(truth_ids_in(sim, "merchant"))
    assert ids <= set(truth_ids_in(sim, "network"))


def test_missing_in_merchant(sim, lab):
    ids = ids_with(lab, BreakType.MISSING_IN_MERCHANT)
    assert ids.isdisjoint(truth_ids_in(sim, "merchant"))
    assert ids <= set(truth_ids_in(sim, "bank"))


def test_refund_unsettled(sim, lab):
    ids = ids_with(lab, BreakType.REFUND_UNSETTLED)
    t = sim.truth.set_index("txn_id")
    assert (t.loc[list(ids), "txn_type"] == TxnType.REFUND).all()
    assert ids.isdisjoint(truth_ids_in(sim, "bank"))
    assert t.loc[list(ids), "settle_ts"].isna().all()


def test_duplicates_appear_twice_in_their_view(sim, lab):
    ids = ids_with(lab, BreakType.DUPLICATE)
    for src in ("merchant", "bank"):
        counts = truth_ids_in(sim, src).value_counts()
        dup_here = set(lab.index[(lab["break_type"] == "DUPLICATE") & (lab["break_view"] == src)])
        assert (counts.loc[list(dup_here)] == 2).all()
        assert set(counts[counts > 1].index) == dup_here
    assert len(ids) == round(N * 0.015)


def test_amount_mismatch_only_in_bank(sim, lab):
    ids = ids_with(lab, BreakType.AMOUNT_MISMATCH)
    rm = sim.refmap[sim.refmap["source"] == "bank"].reset_index(drop=True)
    bank = sim.bank.assign(truth_id=rm.set_index("ref").loc[sim.bank["bank_ref"], "txn_id"].values)
    truth_amt = sim.truth.set_index("txn_id")["amount_minor"]
    diff = bank["amount_minor"].to_numpy() != truth_amt.loc[bank["truth_id"]].to_numpy()
    assert set(bank.loc[diff, "truth_id"]) == ids


def test_settlement_lag(sim, lab):
    t = sim.truth.set_index("txn_id")
    settled = t[t["settle_ts"].notna()]
    lag_days = settled["settle_ts"].astype("int64") // DAY - settled["auth_ts"] // DAY
    late = lab.loc[settled.index, "break_type"] == BreakType.LATE_SETTLEMENT
    assert (lag_days[late] > SETTLEMENT_SLA_DAYS).all()
    assert (lag_days[~late] <= SETTLEMENT_SLA_DAYS).all()
    assert (lag_days >= 1).all()


def test_corrupted_ids_only_on_clean_rows_and_never_valid(sim, lab):
    corrupted = lab[lab["id_corrupted_in"] != ""]
    assert (corrupted["break_type"] == "").all()
    assert len(corrupted) > 0.05 * N  # ~3% per view x 3 views
    real = set(sim.truth["txn_id"])
    for view in (sim.merchant, sim.network, sim.bank):
        bad = view["txn_id"][~view["txn_id"].isin(real)]
        assert ((bad == "") | bad.str[2:].str.contains("[A-Z]")).all()


def test_garbled_ids_never_collide(sim):
    real = set(sim.truth["txn_id"])
    for view in (sim.merchant, sim.network, sim.bank):
        bad = view["txn_id"][(view["txn_id"] != "") & ~view["txn_id"].isin(real)]
        assert bad.is_unique


def test_merchant_clock_skew_is_small(sim):
    rm = sim.refmap[sim.refmap["source"] == "merchant"].set_index("ref")["txn_id"]
    truth_ts = sim.truth.set_index("txn_id")["auth_ts"]
    skew = (
        sim.merchant["auth_ts"].to_numpy()
        - truth_ts.loc[rm.loc[sim.merchant["merchant_ref"]]].to_numpy()
    )
    assert np.abs(skew).max() <= 90


# ---- injected fraud ---------------------------------------------------------


def _fraud(sim, lab, ft):
    ids = lab.index[lab["fraud_type"] == ft]
    return sim.truth.set_index("txn_id").loc[ids]


def test_fraud_rate(lab):
    assert lab["is_fraud"].sum() == round(N * 0.01)
    assert set(lab.loc[lab["is_fraud"] == 1, "fraud_type"]) == {f.value for f in FraudType}


def test_velocity_bursts(sim, lab):
    f = _fraud(sim, lab, FraudType.VELOCITY)
    for _, g in f.groupby("pan_token"):
        span = g["auth_ts"].max() - g["auth_ts"].min()
        # a card could be hit by two bursts on different days; check per burst
        if span < 600:
            assert len(g) >= 8
    assert (f["mcc"] == 5815).all()


def test_impossible_travel(sim, lab):
    t = sim.truth.sort_values("auth_ts")
    prev = t.groupby("pan_token")[["lat", "lon", "auth_ts"]].shift(1)
    is_it = (lab.loc[t["txn_id"], "fraud_type"] == FraudType.IMPOSSIBLE_TRAVEL).to_numpy()
    km = haversine_km(prev["lat"], prev["lon"], t["lat"], t["lon"])[is_it]
    hours = ((t["auth_ts"] - prev["auth_ts"]) / 3600)[is_it]
    # the immediately-preceding txn may be another legit one; most must be implausible
    assert ((km / hours.clip(lower=1 / 60)) > 900).mean() > 0.8


def test_amount_spike(sim, lab):
    t = sim.truth
    legit_median = (
        t[lab.loc[t["txn_id"], "is_fraud"].to_numpy() == 0]
        .groupby("pan_token")["amount_minor"]
        .median()
    )
    f = _fraud(sim, lab, FraudType.AMOUNT_SPIKE)
    ratio = f["amount_minor"].to_numpy() / legit_median.loc[f["pan_token"]].to_numpy()
    assert np.median(ratio) > 10


def test_odd_hours_new_mcc(sim, lab):
    f = _fraud(sim, lab, FraudType.ODD_HOURS_NEW_MCC)
    hour = (f["auth_ts"] // 3600) % 24
    assert hour.between(1, 4).all()
    assert f["mcc"].isin([5944, 7995, 4829]).all()
    legit = sim.truth[lab.loc[sim.truth["txn_id"], "is_fraud"].to_numpy() == 0]
    used = set(zip(legit["pan_token"], legit["mcc"], strict=True))
    assert not any((p, m) in used for p, m in zip(f["pan_token"], f["mcc"], strict=True))


# ---- IO & CLI ---------------------------------------------------------------


def test_write_and_load_roundtrip(tmp_path):
    res = generate(SimConfig(n=1_000, seed=3))
    write_outputs(res, tmp_path)
    back = load_outputs(tmp_path)
    pd.testing.assert_frame_equal(back.bank, res.bank, check_dtype=False)
    pd.testing.assert_frame_equal(back.labels, res.labels, check_dtype=False)
    assert back.merchant["txn_id"].eq("").sum() == res.merchant["txn_id"].eq("").sum()


def test_cli_generate(tmp_path, capsys):
    assert main(["generate", "--n", "1000", "--seed", "1", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Injected breaks" in out
    for name in ("merchant_ledger.csv", "network_log.csv", "bank_settlement.csv"):
        assert (tmp_path / name).exists()
    assert (tmp_path / "truth" / "labels.csv").exists()


def test_config_validation():
    with pytest.raises(ValueError):
        SimConfig(n=10)
    with pytest.raises(ValueError):
        SimConfig(break_rate=0.5)
