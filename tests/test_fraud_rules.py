import numpy as np
import pandas as pd
import pytest

from ledgerlens.recon import engine_cpp
from ledgerlens.simulator import SimConfig, generate

pytestmark = pytest.mark.skipif(not engine_cpp.available(), reason="C++ module not built")


@pytest.fixture(scope="module")
def scored():
    from ledgerlens.fraud.rules import score_frame

    r = generate(SimConfig(n=50_000, seed=21))
    net = r.network
    rm = r.refmap[r.refmap["source"] == "network"].set_index("ref")["txn_id"]
    lab = r.labels.set_index("txn_id").loc[rm.loc[net["network_ref"]].to_numpy()]
    lab.index = net.index
    return net, score_frame(net), lab


def test_output_aligned_with_input_even_if_unsorted(scored):
    from ledgerlens.fraud.rules import score_frame

    net, sc, _ = scored
    shuffled = net.sample(frac=1.0, random_state=0)
    sc2 = score_frame(shuffled)
    assert list(sc2.index) == list(shuffled.index)
    pd.testing.assert_frame_equal(sc2.loc[net.index], sc)


def test_flagged_rows_have_reasons(scored):
    _, sc, _ = scored
    assert (sc.loc[sc["rule_flagged"], "reasons"] != "").all()
    assert (sc.loc[sc["rule_flags"] == 0, "reasons"] == "").all()
    assert sc["rule_score"].between(0, 1).all()


@pytest.mark.parametrize(
    "fraud_type,min_recall",
    [("VELOCITY", 0.75), ("IMPOSSIBLE_TRAVEL", 0.95), ("ODD_HOURS_NEW_MCC", 0.7)],
)
def test_rules_catch_injected_fraud(scored, fraud_type, min_recall):
    _, sc, lab = scored
    m = lab["fraud_type"] == fraud_type
    assert sc.loc[m, "rule_flagged"].mean() >= min_recall


def test_precise_rules_are_precise(scored):
    _, sc, lab = scored
    y = lab["is_fraud"] == 1
    for rule in ("rule_velocity", "rule_impossible_travel"):
        fired = sc[rule]
        assert (fired & y).sum() / fired.sum() > 0.8, rule


def test_streaming_single_txn_api():
    from ledgerlens.fraud.rules import new_engine

    eng = new_engine()
    t = 1_793_491_200 + 12 * 3600
    eng.score("tok", 5411, 1000, "INR", t, 19.07, 72.87)
    out = eng.score("tok", 5411, 1000, "INR", t + 1800, 28.61, 77.20)  # Mumbai -> Delhi
    assert out["flagged"] and "IMPOSSIBLE_TRAVEL" in out["reasons"]
    assert out["speed_kmh"] > 2000
    assert eng.cards == 1


def test_config_kwargs_validated():
    from ledgerlens.fraud.rules import new_engine

    new_engine(velocity_count=10, weights=[0.1] * 5)
    with pytest.raises(ValueError):
        new_engine(no_such_option=1)
    with pytest.raises(ValueError):
        new_engine(weights=[0.1, 0.2])


def test_missing_columns_rejected():
    from ledgerlens.fraud.rules import score_frame

    with pytest.raises(ValueError, match="missing columns"):
        score_frame(pd.DataFrame({"pan_token": ["a"], "auth_ts": np.array([1])}))
