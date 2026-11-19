"""Inject labelled fraud patterns on top of legitimate card activity.

Each pattern mimics a real attack:
* VELOCITY           - card testing: 8-15 tiny charges at one online merchant in < 10 min
* IMPOSSIBLE_TRAVEL  - the card is used in a city > 1500 km away from its last legit
                       use, 10 min - 2 h later (implies > 750 km/h travel)
* AMOUNT_SPIKE       - a purchase 15-40x the card's median ticket, at electronics/jewelry
* ODD_HOURS_NEW_MCC  - account takeover: 1-5am charge in a risky category the card never used
"""

from __future__ import annotations

import numpy as np

from ledgerlens.schema import FraudType, TxnType
from ledgerlens.simulator import reference as ref
from ledgerlens.simulator.truth import Cols, concat_cols, make_cols
from ledgerlens.simulator.world import SECONDS_PER_DAY, SimConfig, World

FRAUD_SPLIT = {
    FraudType.VELOCITY: 0.35,
    FraudType.IMPOSSIBLE_TRAVEL: 0.20,
    FraudType.AMOUNT_SPIKE: 0.25,
    FraudType.ODD_HOURS_NEW_MCC: 0.20,
}
FAR_KM = 1500.0


def split_counts(n_fraud: int) -> dict[FraudType, int]:
    types = list(FRAUD_SPLIT)
    counts = {t: int(round(n_fraud * FRAUD_SPLIT[t])) for t in types[:-1]}
    counts[types[-1]] = n_fraud - sum(counts.values())
    if counts[types[-1]] < 0:  # rounding overshoot on tiny n
        counts[types[0]] += counts[types[-1]]
        counts[types[-1]] = 0
    return counts


def _velocity(cfg: SimConfig, world: World, rng, n: int) -> Cols:
    sizes: list[int] = []
    remaining = n
    while remaining > 0:
        s = min(int(rng.integers(8, 16)), remaining)
        sizes.append(s)
        remaining -= s
    if len(sizes) > 1 and sizes[-1] < 8:
        last = sizes.pop()
        sizes[-1] += last
    b = len(sizes)
    card = rng.integers(0, world.n_cards, size=b)
    city = world.card_home[card]
    merchant = world.pick_merchants(rng, city, np.full(b, ref.mcc_index(5815)))
    window = cfg.days * SECONDS_PER_DAY - 600
    start = cfg.t0 + rng.integers(0, window, size=b)

    rep = np.repeat(np.arange(b), sizes)
    offsets = rng.integers(0, 600, size=n)
    ts = start[rep] + offsets
    amount = np.round(rng.uniform(1, 5, size=n) * ref.CITY_FX[city[rep]] * 100)
    return make_cols(
        card[rep], merchant[rep], amount, ts, TxnType.PURCHASE, fraud=FraudType.VELOCITY
    )


def _impossible_travel(world: World, rng, purchases: Cols, n: int) -> Cols:
    anchor = rng.integers(0, len(purchases["card"]), size=n)
    card = purchases["card"][anchor]
    anchor_city = world.merchant_city[purchases["merchant"][anchor]]
    far = ref.CITY_DIST_KM[anchor_city] > FAR_KM  # (n, N_CITY) boolean
    dest = np.argmax(rng.random((n, ref.N_CITY)) * far, axis=1)
    ts = purchases["auth_ts"][anchor] + rng.integers(600, 7200, size=n)
    mcc = rng.choice(ref.N_MCC, size=n, p=ref.LEGIT_MCC_P)
    merchant = world.pick_merchants(rng, dest, mcc)
    amount = world.amount_for(rng, mcc, dest, card) * 2
    return make_cols(
        card, merchant, amount, ts, TxnType.PURCHASE, fraud=FraudType.IMPOSSIBLE_TRAVEL
    )


def _home_profile(world: World, purchases: Cols):
    """Per card: median home-city ticket and number of home-city purchases."""
    card = purchases["card"]
    home_mask = world.merchant_city[purchases["merchant"]] == world.card_home[card]
    c, a = card[home_mask], purchases["amount_minor"][home_mask]
    order = np.lexsort((a, c))
    c, a = c[order], a[order]
    counts = np.bincount(c, minlength=world.n_cards)
    starts = np.cumsum(counts) - counts
    median = np.zeros(world.n_cards, dtype=np.int64)
    has = counts > 0
    median[has] = a[starts[has] + counts[has] // 2]
    return median, counts


def _random_time(cfg: SimConfig, rng, n: int, hour_lo: int, hour_hi: int) -> np.ndarray:
    day = rng.integers(0, cfg.days, size=n)
    return cfg.t0 + day * SECONDS_PER_DAY + rng.integers(hour_lo * 3600, hour_hi * 3600, size=n)


def _amount_spike(cfg, world: World, rng, eligible: np.ndarray, median, n: int) -> Cols:
    card = rng.choice(eligible, size=n)
    city = world.card_home[card]
    mcc = rng.choice([ref.mcc_index(5732), ref.mcc_index(5944)], size=n)
    merchant = world.pick_merchants(rng, city, mcc)
    amount = np.round(median[card] * rng.uniform(15, 40, size=n))
    ts = _random_time(cfg, rng, n, 10, 20)
    return make_cols(card, merchant, amount, ts, TxnType.PURCHASE, fraud=FraudType.AMOUNT_SPIKE)


def _odd_hours_new_mcc(cfg, world: World, rng, eligible, purchases: Cols, n: int) -> Cols:
    used = set((purchases["card"] * ref.N_MCC + world.merchant_mcc[purchases["merchant"]]).tolist())
    cards, mccs = [], []
    while len(cards) < n:
        c = int(rng.choice(eligible))
        for m in rng.permutation(ref.RISKY_MCC_IDX):
            key = c * ref.N_MCC + int(m)
            if key not in used:
                cards.append(c)
                mccs.append(int(m))
                used.add(key)  # second charge in same category would no longer be "new"
                break
    card = np.array(cards, dtype=np.int64)
    mcc = np.array(mccs, dtype=np.int64)
    city = world.card_home[card]
    merchant = world.pick_merchants(rng, city, mcc)
    amount = world.amount_for(rng, mcc, city, card)
    ts = _random_time(cfg, rng, n, 1, 5)
    return make_cols(
        card, merchant, amount, ts, TxnType.PURCHASE, fraud=FraudType.ODD_HOURS_NEW_MCC
    )


def gen_fraud(cfg: SimConfig, world: World, rng, purchases: Cols, n_fraud: int) -> Cols:
    counts = split_counts(n_fraud)
    median, n_home = _home_profile(world, purchases)
    eligible = np.flatnonzero(n_home >= 5)
    if len(eligible) == 0:
        eligible = np.flatnonzero(n_home >= 1)
    parts = [
        _velocity(cfg, world, rng, counts[FraudType.VELOCITY]),
        _impossible_travel(world, rng, purchases, counts[FraudType.IMPOSSIBLE_TRAVEL]),
        _amount_spike(cfg, world, rng, eligible, median, counts[FraudType.AMOUNT_SPIKE]),
        _odd_hours_new_mcc(
            cfg, world, rng, eligible, purchases, counts[FraudType.ODD_HOURS_NEW_MCC]
        ),
    ]
    return concat_cols(parts)
