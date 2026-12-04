import json

import numpy as np
import pandas as pd
import pytest

from ledgerlens.recon import engine_cpp

pytestmark = pytest.mark.skipif(not engine_cpp.available(), reason="C++ module not built")


@pytest.fixture(scope="module")
def trained():
    from ledgerlens.fraud.dataset import synthetic_dataset
    from ledgerlens.fraud.model import train
    from ledgerlens.simulator import SimConfig, generate

    ds = synthetic_dataset(generate(SimConfig(n=60_000, seed=3)))
    model, report = train(ds.X, ds.y, ds.order_key, ds.rule_score, ds.categorical, seed=0)
    return ds, model, report


def test_time_split_is_chronological():
    from ledgerlens.fraud.model import time_split

    ts = np.random.default_rng(0).permutation(1000)
    tr, va, te = time_split(ts)
    assert len(tr) == 600 and len(va) == 150 and len(te) == 250
    assert ts[tr].max() < ts[va].min() and ts[va].max() < ts[te].min()


def test_features_are_finite_and_complete(trained):
    from ledgerlens.fraud.model import SYNTH_FEATURES

    ds, _, _ = trained
    assert list(ds.X.columns) == SYNTH_FEATURES
    assert np.isfinite(ds.X.to_numpy()).all()


def test_model_beats_rules_and_report_is_complete(trained):
    _, model, rep = trained
    m = rep["test_metrics"]
    assert set(m) == {
        "rules only (flag >= 0.5)",
        "isolation forest (unsupervised)",
        "gradient boosting",
        "combined (stacked)",
    }
    assert m["combined (stacked)"]["pr_auc"] > m["rules only (flag >= 0.5)"]["pr_auc"]
    assert m["combined (stacked)"]["pr_auc"] > 0.7
    assert 0 < model.threshold < 1
    # accuracy is a useless metric here: the trivial classifier already scores ~99%
    assert rep["always_legit_accuracy"] > 0.98


def test_save_load_roundtrip(trained, tmp_path):
    from ledgerlens.fraud.model import FraudModel

    ds, model, _ = trained
    path = model.save(tmp_path / "m.joblib")
    loaded = FraudModel.load(path)
    sample = ds.X.iloc[:500]
    pd.testing.assert_frame_equal(model.score(sample), loaded.score(sample))
    assert loaded.threshold == model.threshold


def test_load_rejects_other_objects(tmp_path):
    import joblib

    from ledgerlens.fraud.model import FraudModel

    joblib.dump({"not": "a model"}, tmp_path / "x.joblib")
    with pytest.raises(TypeError):
        FraudModel.load(tmp_path / "x.joblib")


def _fake_kaggle(path, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.03).astype(int)
    df = pd.DataFrame({"Time": np.sort(rng.uniform(0, 172_800, n))})
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(size=n) + (2.5 * y if i in (4, 11, 14) else 0)
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = y
    df.to_csv(path, index=False)


def test_kaggle_loader_and_training(tmp_path):
    from ledgerlens.fraud.dataset import kaggle_dataset
    from ledgerlens.fraud.model import train

    _fake_kaggle(tmp_path / "creditcard.csv")
    ds = kaggle_dataset(tmp_path / "creditcard.csv")
    assert ds.X.shape[1] == 30 and ds.rule_score is None
    _, rep = train(ds.X, ds.y, ds.order_key, None, ds.categorical)
    assert "rules only (flag >= 0.5)" not in rep["test_metrics"]
    assert rep["test_metrics"]["gradient boosting"]["pr_auc"] > 0.5


def test_kaggle_loader_rejects_wrong_file(tmp_path):
    from ledgerlens.fraud.dataset import kaggle_dataset

    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="not the Kaggle"):
        kaggle_dataset(tmp_path / "bad.csv")


def test_cli_train(tmp_path, capsys):
    from ledgerlens.cli import main

    _fake_kaggle(tmp_path / "creditcard.csv")
    csv = str(tmp_path / "creditcard.csv")
    args = ["train", "--n", "30000", "--seed", "1", "--model", str(tmp_path / "m.joblib"),
            "--report-dir", str(tmp_path), "--kaggle", csv]  # fmt: skip
    assert main(args) == 0
    rep = json.loads((tmp_path / "ml_results.json").read_text())
    assert rep["synthetic"]["test_metrics"] and rep["kaggle"]["test_metrics"]
    assert (tmp_path / "fraud_model_kaggle.joblib").exists()
    assert "Why accuracy is misleading" in (tmp_path / "ml_results.md").read_text()


def test_cli_train_without_kaggle(tmp_path):
    from ledgerlens.fraud.training import run

    reports = run(n=30_000, seed=2, model_path=tmp_path / "m.joblib", report_dir=tmp_path,
                  kaggle_path=tmp_path / "missing.csv")  # fmt: skip
    assert reports["kaggle"] is None
    assert "Not run" in (tmp_path / "ml_results.md").read_text()
