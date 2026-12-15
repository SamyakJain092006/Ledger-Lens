"""ML fraud model: Isolation Forest + gradient boosting, stacked with the rule score.

Pipeline
--------
1. Features: rule-engine signals (velocity, travel speed, amount z-score, ...), the rule
   flags and score, log amount in USD, hour of day and merchant category.
2. Time-based split (train 60% / validation 15% / test 25% of rows in time order). A
   random split would leak each card's future behaviour into training.
3. Isolation Forest (unsupervised anomaly score) and HistGradientBoosting (supervised).
   Class imbalance (~1% fraud): GBM is tried with and without balanced class weights; the
   variant with the better validation PR-AUC is kept.
4. A logistic-regression stacker combines rules + IF + GBM into one probability. It and
   the decision threshold (max F1) are fit on the validation slice only; the test slice
   is used once, for the reported metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from ledgerlens.fraud.rules import RULE_NAMES
from ledgerlens.simulator.reference import FX_PER_USD, MCC_CODE

MCC_INDEX = {int(c): i for i, c in enumerate(MCC_CODE)}
SMALL_BATCH = 256
OTHER_MCC = len(MCC_INDEX)
RULE_FLAG_COLUMNS = [f"rule_{n.lower()}" for n in RULE_NAMES]
SYNTH_FEATURES = [
    "log_amount_usd",
    "velocity_count",
    "log_seconds_since_last",
    "is_first_txn",
    "log_distance_km",
    "log_speed_kmh",
    "amount_z",
    "log_amount_ratio",
    "log_history_len",
    "new_mcc",
    "hour",
    "hour_sin",
    "hour_cos",
    "mcc_idx",
    *RULE_FLAG_COLUMNS,
    "rule_score",
]
CATEGORICAL = ["mcc_idx"]


def build_features(txns: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Model features from raw transactions + the rule engine's output (same index)."""
    rate = txns["currency"].map(FX_PER_USD).fillna(1.0).to_numpy()
    since = rules["seconds_since_last"].to_numpy(dtype=float)
    hour = rules["hour"].to_numpy(dtype=float)
    X = pd.DataFrame(index=txns.index)
    X["log_amount_usd"] = np.log1p(txns["amount_minor"].to_numpy() / 100.0 / rate)
    X["velocity_count"] = rules["velocity_count"].to_numpy(dtype=float)
    X["log_seconds_since_last"] = np.log1p(np.maximum(since, 0))
    X["is_first_txn"] = (since < 0).astype(float)
    X["log_distance_km"] = np.log1p(rules["distance_km"].to_numpy(dtype=float))
    X["log_speed_kmh"] = np.log1p(rules["speed_kmh"].to_numpy(dtype=float))
    X["amount_z"] = np.clip(rules["amount_z"].to_numpy(dtype=float), -10, 50)
    X["log_amount_ratio"] = np.log(np.maximum(rules["amount_ratio"].to_numpy(dtype=float), 1e-6))
    X["log_history_len"] = np.log1p(rules["history_len"].to_numpy(dtype=float))
    X["new_mcc"] = rules["new_mcc"].astype(float).to_numpy()
    X["hour"] = hour
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["mcc_idx"] = txns["mcc"].map(MCC_INDEX).fillna(OTHER_MCC).astype(int).to_numpy()
    for c in RULE_FLAG_COLUMNS:
        X[c] = rules[c].astype(float).to_numpy()
    X["rule_score"] = rules["rule_score"].to_numpy(dtype=float)
    return X[SYNTH_FEATURES]


def time_split(order_key: np.ndarray, train=0.60, val=0.15) -> tuple[np.ndarray, ...]:
    """Positional indices of train / validation / test slices in time order."""
    idx = np.argsort(order_key, kind="stable")
    n = len(idx)
    a, b = int(n * train), int(n * (train + val))
    return idx[:a], idx[a:b], idx[b:]


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


def metrics_at(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = score >= threshold
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "flagged": int(pred.sum()),
    }


@dataclass
class FraudModel:
    features: list[str]
    gbm: HistGradientBoostingClassifier
    iso: IsolationForest
    stacker: LogisticRegression
    stack_inputs: list[str]  # which of gbm / iso / rule feed the stacker
    threshold: float
    meta: dict = field(default_factory=dict)

    def _base_scores(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """GBM probability and IF anomaly score, each computed exactly once.

        Small batches (e.g. one API request) run single-threaded: spinning up OpenMP /
        joblib workers for one row costs far more than the prediction itself.
        """
        Xf = X[self.features]
        if len(Xf) < SMALL_BATCH:
            with threadpool_limits(1):
                p = self.gbm.predict_proba(Xf)[:, 1]
                a = -self.iso.score_samples(Xf)
        else:
            p = self.gbm.predict_proba(Xf)[:, 1]
            a = -self.iso.score_samples(Xf)
        return p, a

    def _stack_matrix(self, p: np.ndarray, a: np.ndarray, X: pd.DataFrame) -> np.ndarray:
        cols = []
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        for name in self.stack_inputs:
            if name == "gbm":
                cols.append(np.log(pc / (1 - pc)))
            elif name == "iso":
                cols.append(a)
            elif name == "rule":
                cols.append(X["rule_score"].to_numpy())
        return np.column_stack(cols)

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row gbm probability, isolation-forest anomaly score and final score."""
        p, a = self._base_scores(X)
        return pd.DataFrame(
            {
                "ml_probability": p,
                "anomaly_score": a,
                "fraud_score": self.stacker.predict_proba(self._stack_matrix(p, a, X))[:, 1],
            },
            index=X.index,
        )

    def decide(self, fraud_score) -> np.ndarray:
        return np.asarray(fraud_score) >= self.threshold

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> FraudModel:
        model = joblib.load(path)
        if not isinstance(model, FraudModel):
            raise TypeError(f"{path} does not contain a FraudModel")
        return model


def train(
    X: pd.DataFrame,
    y: np.ndarray,
    order_key: np.ndarray,
    rule_score: np.ndarray | None = None,
    categorical: list[str] | None = None,
    seed: int = 42,
) -> tuple[FraudModel, dict]:
    """Train IF + GBM + stacker with a time-based split. Returns (model, report)."""
    y = np.asarray(y).astype(int)
    tr, va, te = time_split(order_key)
    features = list(X.columns)
    cat = [c for c in (categorical or []) if c in features]
    cat_mask = [c in cat for c in features] if cat else None

    iso = IsolationForest(
        n_estimators=100, max_samples=min(4096, len(tr)), random_state=seed, n_jobs=-1
    )
    iso.fit(X.iloc[tr])

    candidates = {}
    for cw in (None, "balanced"):
        g = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            categorical_features=cat_mask,
            class_weight=cw,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=seed,
        )
        g.fit(X.iloc[tr], y[tr])
        val_ap = average_precision_score(y[va], g.predict_proba(X.iloc[va])[:, 1])
        candidates[str(cw)] = (val_ap, g)
    best_cw = max(candidates, key=lambda k: candidates[k][0])
    gbm = candidates[best_cw][1]

    stack_inputs = ["gbm", "iso"] + (["rule"] if rule_score is not None else [])
    model = FraudModel(features, gbm, iso, LogisticRegression(), stack_inputs, 0.5)
    model.iso.n_jobs = 1  # parallel scoring only pays off for large batches
    p_va, a_va = model._base_scores(X.iloc[va])
    model.stacker.fit(model._stack_matrix(p_va, a_va, X.iloc[va]), y[va])
    val_scores = model.score(X.iloc[va])
    model.threshold = best_f1_threshold(y[va], val_scores["fraud_score"].to_numpy())

    # ---- report on the untouched test slice -------------------------------------
    test = model.score(X.iloc[te])
    yt = y[te]
    va_iso = val_scores["anomaly_score"].to_numpy()
    va_gbm = val_scores["ml_probability"].to_numpy()
    rows = {}
    if rule_score is not None:
        rs = np.asarray(rule_score)
        rows["rules only (flag >= 0.5)"] = metrics_at(yt, rs[te], 0.5)
    rows["isolation forest (unsupervised)"] = metrics_at(
        yt, test["anomaly_score"].to_numpy(), best_f1_threshold(y[va], va_iso)
    )
    rows["gradient boosting"] = metrics_at(
        yt, test["ml_probability"].to_numpy(), best_f1_threshold(y[va], va_gbm)
    )
    rows["combined (stacked)"] = metrics_at(yt, test["fraud_score"].to_numpy(), model.threshold)

    report = {
        "rows": {"train": len(tr), "validation": len(va), "test": len(te)},
        "fraud_rate": {
            "train": float(y[tr].mean()),
            "validation": float(y[va].mean()),
            "test": float(yt.mean()),
        },
        "gbm_class_weight": best_cw,
        "gbm_val_pr_auc": {k: float(v[0]) for k, v in candidates.items()},
        "gbm_iterations": int(gbm.n_iter_),
        "always_legit_accuracy": float(1 - yt.mean()),
        "test_metrics": rows,
        "sklearn": sklearn.__version__,
    }
    model.meta = report
    return model, report
