"""Real-time scoring service: streaming rules (C++) + ML model -> decision."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from ledgerlens.fraud.model import FraudModel, build_features
from ledgerlens.fraud.rules import RULE_NAMES, new_engine, score_frame

log = logging.getLogger(__name__)

APPROVE, REVIEW, DECLINE = "APPROVE", "REVIEW", "DECLINE"


class ScoringService:
    """Holds one stateful rule engine (per-card history) and the trained model.

    The C++ engine is not thread-safe, so calls are serialised with a lock; each call
    takes microseconds, so this is not a bottleneck at API request rates.
    """

    def __init__(self, model_path: str | Path | None):
        self.engine = new_engine()
        self.lock = threading.Lock()
        self.model: FraudModel | None = None
        if model_path and Path(model_path).exists():
            self.model = FraudModel.load(model_path)
            log.info("fraud model loaded", extra={"model_path": str(model_path)})
        else:
            log.warning("no fraud model found; scoring with rules only",
                        extra={"model_path": str(model_path)})  # fmt: skip

    def score(self, txn: dict) -> dict:
        with self.lock:
            r = self.engine.score(
                txn["pan_token"], txn["mcc"], txn["amount_minor"], txn["currency"],
                txn["auth_ts"], txn["lat"], txn["lon"],
            )  # fmt: skip
        fired = [RULE_NAMES[i] for i in range(len(RULE_NAMES)) if r["flags"] & (1 << i)]
        out = {
            "rule_score": r["rule_score"],
            "rule_flagged": r["flagged"],
            "rules_fired": fired,
            "reasons": [x for x in r["reasons"].split("; ") if x],
            "ml_probability": None,
            "anomaly_score": None,
        }
        if self.model is None:
            out["fraud_score"] = r["rule_score"]
            out["decision"] = DECLINE if r["flagged"] else APPROVE
            return out

        rules_row = {k: r[k] for k in ("velocity_count", "seconds_since_last", "distance_km",
                                       "speed_kmh", "amount_z", "amount_ratio", "history_len",
                                       "new_mcc", "hour")}  # fmt: skip
        for i, name in enumerate(RULE_NAMES):
            rules_row[f"rule_{name.lower()}"] = bool(r["flags"] & (1 << i))
        rules_row["rule_score"] = r["rule_score"]
        txn_df = pd.DataFrame([{k: txn[k] for k in ("amount_minor", "currency", "mcc")}])
        X = build_features(txn_df, pd.DataFrame([rules_row]))
        s = self.model.score(X).iloc[0]
        out["ml_probability"] = float(s["ml_probability"])
        out["anomaly_score"] = float(s["anomaly_score"])
        out["fraud_score"] = float(s["fraud_score"])
        if self.model.decide([s["fraud_score"]])[0]:
            out["decision"] = DECLINE
        elif r["flagged"]:
            out["decision"] = REVIEW  # rules object but the model is not convinced
        else:
            out["decision"] = APPROVE
        return out

    def score_batch(self, txns: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring of many transactions (time-ordered through this service's
        rule engine, so per-card state carries over). Same decision logic as score()."""
        with self.lock:
            rules = score_frame(txns, engine=self.engine)
        out = pd.DataFrame(index=txns.index)
        out["rule_score"] = rules["rule_score"]
        out["rules_fired"] = [
            ",".join(RULE_NAMES[i] for i in range(len(RULE_NAMES)) if f & (1 << i))
            for f in rules["rule_flags"]
        ]
        out["reasons"] = rules["reasons"]
        flagged = rules["rule_flagged"].to_numpy()
        if self.model is None:
            out["ml_probability"] = None
            out["fraud_score"] = out["rule_score"]
            out["decision"] = np.where(flagged, DECLINE, APPROVE)
            return out
        s = self.model.score(build_features(txns, rules))
        out["ml_probability"] = s["ml_probability"]
        out["fraud_score"] = s["fraud_score"]
        declined = self.model.decide(s["fraud_score"])
        out["decision"] = np.where(declined, DECLINE, np.where(flagged, REVIEW, APPROVE))
        return out
