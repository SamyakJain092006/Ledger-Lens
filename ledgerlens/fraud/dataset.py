"""Training data: synthetic (simulator output) or the public Kaggle credit-card dataset.

Kaggle "Credit Card Fraud Detection" (ULB): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Download creditcard.csv manually and place it at data/raw/creditcard.csv. Columns: Time
(seconds since the first transaction), V1..V28 (PCA-anonymised), Amount, Class (1 = fraud).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ledgerlens.fraud.model import CATEGORICAL, build_features
from ledgerlens.fraud.rules import score_frame
from ledgerlens.simulator import SimResult

KAGGLE_DEFAULT_PATH = Path("data/raw/creditcard.csv")
KAGGLE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    order_key: np.ndarray
    rule_score: np.ndarray | None
    categorical: list[str]
    txns: pd.DataFrame | None = None  # raw rows, for the synthetic set
    fraud_type: np.ndarray | None = None


def network_labels(sim: SimResult) -> pd.DataFrame:
    """Ground-truth labels aligned with sim.network rows (via refmap, since a network
    row's own txn_id may be corrupted)."""
    rm = sim.refmap[sim.refmap["source"] == "network"].set_index("ref")["txn_id"]
    lab = sim.labels.set_index("txn_id").loc[rm.loc[sim.network["network_ref"]].to_numpy()]
    lab = lab.reset_index()
    lab.index = sim.network.index
    return lab


def synthetic_dataset(sim: SimResult) -> Dataset:
    txns = sim.network
    rules = score_frame(txns)
    lab = network_labels(sim)
    return Dataset(
        name="synthetic",
        X=build_features(txns, rules),
        y=(lab["is_fraud"].to_numpy() == 1).astype(int),
        order_key=txns["auth_ts"].to_numpy(),
        rule_score=rules["rule_score"].to_numpy(),
        categorical=CATEGORICAL,
        txns=txns,
        fraud_type=lab["fraud_type"].to_numpy(),
    )


def kaggle_dataset(path: str | Path = KAGGLE_DEFAULT_PATH) -> Dataset:
    df = pd.read_csv(path)
    missing = set(KAGGLE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is not the Kaggle creditcard.csv (missing {sorted(missing)})")
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"].clip(lower=0))
    X["hour"] = (df["Time"] // 3600) % 24
    return Dataset(
        name="kaggle",
        X=X,
        y=df["Class"].astype(int).to_numpy(),
        order_key=df["Time"].to_numpy(),
        rule_score=None,
        categorical=[],
    )
