"""The C++ engine must produce exactly the same result as the pandas reference."""

import numpy as np
import pandas as pd
import pytest

from ledgerlens.recon import ReconConfig, Sources, engine_cpp, reconcile
from ledgerlens.simulator import SimConfig, generate

pytestmark = pytest.mark.skipif(not engine_cpp.available(), reason="C++ module not built")


def assert_same(sources, cfg=None):
    py = reconcile(sources, cfg, engine="python")
    cc = reconcile(sources, cfg, engine="cpp")
    pd.testing.assert_frame_equal(py.matches, cc.matches)
    pd.testing.assert_frame_equal(py.breaks, cc.breaks)
    assert cc.core_ms is not None and cc.core_ms >= 0
    return py


@pytest.mark.parametrize(
    "sim_cfg",
    [
        SimConfig(n=20_000, seed=1),
        SimConfig(n=20_000, seed=2, id_corrupt_rate=0.30),  # heavy fuzzy matching
        SimConfig(n=5_000, seed=3, break_rate=0.05, fraud_rate=0.05),
        SimConfig(n=2_000, seed=4, days=1),  # dense: many same-card collisions
    ],
    ids=["default", "dirty-ids", "many-breaks", "dense"],
)
def test_identical_on_simulated_data(sim_cfg):
    r = generate(sim_cfg)
    assert_same(Sources(r.merchant, r.network, r.bank))


@pytest.mark.parametrize(
    "cfg",
    [
        ReconConfig(time_window_s=30),  # tighter than merchant clock skew -> misses
        ReconConfig(amount_tol_bps=0, amount_tol_abs=0),
        ReconConfig(amount_tol_bps=10_000, time_window_s=3600, sla_days=0),
    ],
    ids=["narrow-window", "zero-tolerance", "loose"],
)
def test_identical_under_different_tolerances(cfg):
    r = generate(SimConfig(n=10_000, seed=9, id_corrupt_rate=0.2))
    res = assert_same(Sources(r.merchant, r.network, r.bank), cfg)
    assert len(res.breaks) > 0


def test_identical_when_rows_are_shuffled():
    r = generate(SimConfig(n=10_000, seed=5, id_corrupt_rate=0.2))
    rng = np.random.default_rng(0)

    def shuffle(df):
        return df.iloc[rng.permutation(len(df))].reset_index(drop=True)

    base = assert_same(Sources(r.merchant, r.network, r.bank))
    shuffled = assert_same(Sources(shuffle(r.merchant), shuffle(r.network), shuffle(r.bank)))
    pd.testing.assert_frame_equal(base.breaks, shuffled.breaks)
    pd.testing.assert_frame_equal(base.matches, shuffled.matches)


def test_identical_on_empty_inputs():
    r = generate(SimConfig(n=200, seed=1))
    assert_same(Sources(r.merchant.iloc[:0], r.network.iloc[:0], r.bank.iloc[:0]))
    assert_same(Sources(r.merchant, r.network.iloc[:0], r.bank))
