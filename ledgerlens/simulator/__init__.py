"""Synthetic payments data: truth set -> 3 source views with injected breaks and fraud."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ledgerlens.schema import (
    LABEL_COLUMNS,
    SOURCE_FILES,
    TRUTH_COLUMNS,
    TRUTH_DIR,
    TRUTH_FILES,
    Source,
)
from ledgerlens.simulator import reference as ref
from ledgerlens.simulator.fraud import gen_fraud
from ledgerlens.simulator.truth import concat_cols, gen_purchases, gen_refunds
from ledgerlens.simulator.views import build_views, plan_breaks, settle_times
from ledgerlens.simulator.world import SimConfig, World, build_world

__all__ = ["SimConfig", "SimResult", "generate", "write_outputs", "load_outputs"]


@dataclass
class SimResult:
    truth: pd.DataFrame
    labels: pd.DataFrame
    merchant: pd.DataFrame
    network: pd.DataFrame
    bank: pd.DataFrame
    refmap: pd.DataFrame

    def view(self, source: Source) -> pd.DataFrame:
        return {
            Source.MERCHANT: self.merchant,
            Source.NETWORK: self.network,
            Source.BANK: self.bank,
        }[source]


def _to_truth_frame(cols, world: World, rng) -> tuple[pd.DataFrame, np.ndarray]:
    """Sort by time, assign txn_ids, attach merchant attributes. Returns (frame, fraud_type)."""
    n = len(cols["card"])
    order = np.lexsort((np.arange(n), cols["auth_ts"]))
    cols = {k: v[order] for k, v in cols.items()}
    # orig_key points at pre-sort row positions; remap to post-sort positions.
    new_pos = np.empty(n, dtype=np.int64)
    new_pos[order] = np.arange(n)

    txn_id = np.char.add("TX", np.char.zfill(np.arange(1, n + 1).astype(str), 10)).astype(object)
    orig = cols["orig_key"]
    orig_txn_id = np.full(n, "", dtype=object)
    has = orig >= 0
    orig_txn_id[has] = txn_id[new_pos[orig[has]]]

    m = cols["merchant"]
    city = world.merchant_city[m]
    df = pd.DataFrame(
        {
            "txn_id": txn_id,
            "pan_token": world.pan_token[cols["card"]],
            "merchant_id": world.merchant_id[m],
            "mcc": ref.MCC_CODE[world.merchant_mcc[m]],
            "amount_minor": cols["amount_minor"],
            "currency": ref.CITY_CCY[city],
            "txn_type": cols["txn_type"],
            "auth_ts": cols["auth_ts"],
            "settle_ts": pd.array([pd.NA] * n, dtype="Int64"),
            "city": ref.CITY_NAME[city],
            "lat": np.round(world.merchant_lat[m], 5),
            "lon": np.round(world.merchant_lon[m], 5),
            "auth_code": np.char.zfill(rng.integers(0, 1_000_000, size=n).astype(str), 6),
            "orig_txn_id": orig_txn_id,
        }
    )
    return df, cols["fraud_type"]


def generate(cfg: SimConfig) -> SimResult:
    rng = np.random.default_rng(cfg.seed)
    world = build_world(cfg, rng)

    n_fraud = int(round(cfg.n * cfg.fraud_rate))
    n_refund = int(round(cfg.n * cfg.refund_rate))
    n_purchase = cfg.n - n_fraud - n_refund

    purchases = gen_purchases(cfg, world, rng, n_purchase)
    refunds = gen_refunds(rng, purchases, n_refund)
    fraud = gen_fraud(cfg, world, rng, purchases, n_fraud)
    cols = concat_cols([purchases, refunds, fraud])

    truth, fraud_type = _to_truth_frame(cols, world, rng)
    break_type, break_view = plan_breaks(cfg, rng, truth)
    truth["settle_ts"] = settle_times(rng, truth["auth_ts"].to_numpy(), break_type)

    merchant, network, bank, refmap, corrupted = build_views(
        cfg, rng, truth, break_type, break_view
    )

    ids = truth["txn_id"]
    corrupted_in = np.full(len(truth), "", dtype=object)
    for src in (Source.MERCHANT, Source.NETWORK, Source.BANK):
        hit = ids.isin(corrupted[src.value]).to_numpy()
        corrupted_in[hit] = np.where(
            corrupted_in[hit] == "", src.value, corrupted_in[hit] + ";" + src.value
        )

    labels = pd.DataFrame(
        {
            "txn_id": ids,
            "break_type": break_type,
            "break_view": break_view,
            "id_corrupted_in": corrupted_in,
            "is_fraud": (fraud_type != "").astype(np.int8),
            "fraud_type": fraud_type,
        }
    )[LABEL_COLUMNS]
    return SimResult(truth[TRUTH_COLUMNS], labels, merchant, network, bank, refmap)


def write_outputs(result: SimResult, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    (out / TRUTH_DIR).mkdir(parents=True, exist_ok=True)
    paths = {}
    for src, name in SOURCE_FILES.items():
        paths[src.value] = out / name
        result.view(src).to_csv(paths[src.value], index=False)
    for key, frame in (
        ("transactions", result.truth),
        ("labels", result.labels),
        ("refmap", result.refmap),
    ):
        paths[key] = out / TRUTH_DIR / TRUTH_FILES[key]
        frame.to_csv(paths[key], index=False)
    return paths


def load_outputs(out_dir: str | Path) -> SimResult:
    """Read files written by write_outputs back (empty strings stay empty strings)."""
    out = Path(out_dir)

    def read(path: Path) -> pd.DataFrame:
        return pd.read_csv(path, keep_default_na=False, na_values={"settle_ts": [""]}, dtype={
            "txn_id": str, "orig_txn_id": str, "auth_code": str, "id_corrupted_in": str,
            "break_type": str, "break_view": str, "fraud_type": str, "settle_ts": "Int64",
        })  # fmt: skip

    return SimResult(
        truth=read(out / TRUTH_DIR / TRUTH_FILES["transactions"]),
        labels=read(out / TRUTH_DIR / TRUTH_FILES["labels"]),
        merchant=read(out / SOURCE_FILES[Source.MERCHANT]),
        network=read(out / SOURCE_FILES[Source.NETWORK]),
        bank=read(out / SOURCE_FILES[Source.BANK]),
        refmap=read(out / TRUTH_DIR / TRUTH_FILES["refmap"]),
    )
