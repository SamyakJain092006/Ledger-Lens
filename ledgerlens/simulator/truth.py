"""Generate the truth set: what really happened, before any source gets it wrong.

Internally transactions are a dict of numpy arrays ("columns") so that 1M+ rows
can be generated without Python-level loops.
"""

from __future__ import annotations

import numpy as np

from ledgerlens.schema import TxnType
from ledgerlens.simulator import reference as ref
from ledgerlens.simulator.world import SECONDS_PER_DAY, SimConfig, World

Cols = dict[str, np.ndarray]


def make_cols(card, merchant, amount, ts, txn_type: str, orig_key=None, fraud="") -> Cols:
    n = len(card)
    return {
        "card": np.asarray(card, dtype=np.int64),
        "merchant": np.asarray(merchant, dtype=np.int64),
        "amount_minor": np.asarray(amount, dtype=np.int64),
        "auth_ts": np.asarray(ts, dtype=np.int64),
        "txn_type": np.full(n, txn_type, dtype=object),
        "orig_key": (
            np.full(n, -1, dtype=np.int64)
            if orig_key is None
            else np.asarray(orig_key, dtype=np.int64)
        ),
        "fraud_type": np.full(n, fraud, dtype=object) if isinstance(fraud, str) else fraud,
    }


def concat_cols(parts: list[Cols]) -> Cols:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def gen_purchases(cfg: SimConfig, world: World, rng: np.random.Generator, n: int) -> Cols:
    p = world.card_weight / world.card_weight.sum()
    card = rng.choice(world.n_cards, size=n, p=p)
    day = rng.integers(0, cfg.days, size=n)
    hour = rng.choice(24, size=n, p=ref.HOUR_P)
    ts = cfg.t0 + day * SECONDS_PER_DAY + hour * 3600 + rng.integers(0, 3600, size=n)

    on_trip = (
        (world.trip_start[card] >= 0)
        & (day >= world.trip_start[card])
        & (day < world.trip_end[card])
    )
    city = np.where(on_trip, world.trip_city[card], world.card_home[card])
    mcc = rng.choice(ref.N_MCC, size=n, p=ref.LEGIT_MCC_P)
    merchant = world.pick_merchants(rng, city, mcc)
    amount = world.amount_for(rng, mcc, city, card)
    return make_cols(card, merchant, amount, ts, TxnType.PURCHASE)


def gen_refunds(rng: np.random.Generator, purchases: Cols, n: int) -> Cols:
    """Refund a random subset of purchases (full refund 70%, partial 30%)."""
    idx = rng.choice(len(purchases["card"]), size=n, replace=False)
    orig_amt = purchases["amount_minor"][idx]
    partial = np.maximum(1, np.round(orig_amt * rng.uniform(0.2, 0.9, size=n))).astype(np.int64)
    amount = np.where(rng.random(n) < 0.7, orig_amt, partial)
    ts = purchases["auth_ts"][idx] + rng.integers(3600, 10 * SECONDS_PER_DAY, size=n)
    return make_cols(
        purchases["card"][idx],
        purchases["merchant"][idx],
        amount,
        ts,
        TxnType.REFUND,
        orig_key=idx,
    )
