"""Simulation config and the 'world': cards and merchants that transactions draw from."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ledgerlens.simulator import reference as ref

SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class SimConfig:
    """All knobs for one simulation run. Same config + seed => identical output."""

    n: int = 100_000  # total transactions in the truth set
    seed: int = 42
    start: str = "2026-11-01"  # first day of the simulated window (UTC)
    days: int = 30
    refund_rate: float = 0.03  # share of transactions that are refunds
    fraud_rate: float = 0.01  # share of transactions that are fraudulent
    break_rate: float = 0.015  # share of transactions per reconciliation break type
    id_corrupt_rate: float = 0.03  # share of clean rows per source with a blank/garbled txn_id
    travel_card_rate: float = 0.05  # share of cards that take one trip to another city
    txns_per_card: int = 50
    txns_per_merchant: int = 100

    def __post_init__(self) -> None:
        if self.n < 100:
            raise ValueError("n must be >= 100")
        if self.days < 1:
            raise ValueError("days must be >= 1")
        for name in ("refund_rate", "fraud_rate", "break_rate", "id_corrupt_rate"):
            v = getattr(self, name)
            if not 0 <= v < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.refund_rate + self.fraud_rate >= 0.5:
            raise ValueError("refund_rate + fraud_rate too large")
        if 5 * self.break_rate >= 0.9 * (1 - self.refund_rate - self.fraud_rate):
            raise ValueError("break_rate too large for the purchase pool")

    @property
    def t0(self) -> int:
        return int(pd.Timestamp(self.start, tz="UTC").timestamp())

    @property
    def n_cards(self) -> int:
        return max(20, self.n // self.txns_per_card)

    @property
    def n_merchants(self) -> int:
        return max(ref.N_CITY * ref.N_MCC, self.n // self.txns_per_merchant)


@dataclass
class World:
    """Cards and merchants. Arrays are index-aligned (card i = position i)."""

    pan_token: np.ndarray
    card_home: np.ndarray  # city index
    card_mult: np.ndarray  # spending-level multiplier
    card_weight: np.ndarray  # relative activity
    trip_city: np.ndarray  # -1 if no trip
    trip_start: np.ndarray  # day index, -1 if no trip
    trip_end: np.ndarray  # exclusive day index
    merchant_id: np.ndarray
    merchant_city: np.ndarray
    merchant_mcc: np.ndarray  # mcc index (not code)
    merchant_lat: np.ndarray
    merchant_lon: np.ndarray
    group_start: np.ndarray  # merchants are sorted by (city, mcc); key = city*N_MCC + mcc
    group_count: np.ndarray

    @property
    def n_cards(self) -> int:
        return len(self.pan_token)

    def pick_merchants(self, rng: np.random.Generator, city, mcc) -> np.ndarray:
        """Pick one random merchant per (city, mcc) pair. Every pair has >= 1 merchant."""
        key = np.asarray(city) * ref.N_MCC + np.asarray(mcc)
        start = self.group_start[key]
        count = self.group_count[key]
        return start + (rng.random(len(key)) * count).astype(np.int64)

    def amount_for(self, rng: np.random.Generator, mcc, city, card) -> np.ndarray:
        """Realistic ticket size in minor units of the merchant city's currency."""
        mcc = np.asarray(mcc)
        usd = (
            ref.MCC_MEDIAN_USD[mcc] * self.card_mult[card] * rng.lognormal(0.0, ref.MCC_SIGMA[mcc])
        )
        minor = np.round(usd * ref.CITY_FX[city] * 100)
        return np.maximum(minor, 50).astype(np.int64)


def _unique_tokens(rng: np.random.Generator, n: int) -> np.ndarray:
    while True:
        raw = rng.integers(0, 2**63 - 1, size=n, dtype=np.int64)
        if len(np.unique(raw)) == n:
            return np.array([f"tok_{x:016x}" for x in raw])


def build_world(cfg: SimConfig, rng: np.random.Generator) -> World:
    n_c = cfg.n_cards
    home = rng.choice(ref.N_CITY, size=n_c, p=ref.CITY_P)
    has_trip = rng.random(n_c) < cfg.travel_card_rate
    # pick a destination different from home
    dest = rng.integers(0, ref.N_CITY - 1, size=n_c)
    dest = np.where(dest >= home, dest + 1, dest)
    trip_start = rng.integers(0, cfg.days, size=n_c)
    trip_end = trip_start + rng.integers(2, 8, size=n_c)

    # Merchants: one per (city, mcc) so every combination exists, plus weighted extras.
    base_city = np.repeat(np.arange(ref.N_CITY), ref.N_MCC)
    base_mcc = np.tile(np.arange(ref.N_MCC), ref.N_CITY)
    n_extra = cfg.n_merchants - len(base_city)
    mcc_p = ref.LEGIT_MCC_P + 0.002  # a few risky-category merchants too
    mcc_p /= mcc_p.sum()
    city = np.concatenate([base_city, rng.choice(ref.N_CITY, size=n_extra, p=ref.CITY_P)])
    mcc = np.concatenate([base_mcc, rng.choice(ref.N_MCC, size=n_extra, p=mcc_p)])
    order = np.lexsort((mcc, city))
    city, mcc = city[order], mcc[order]
    n_m = len(city)
    ids = rng.permutation(n_m)
    merchant_id = np.char.add("MER", np.char.zfill(ids.astype(str), 6))

    key = city * ref.N_MCC + mcc
    count = np.bincount(key, minlength=ref.N_CITY * ref.N_MCC)
    start = np.cumsum(count) - count

    return World(
        pan_token=_unique_tokens(rng, n_c),
        card_home=home,
        card_mult=rng.lognormal(0.0, 0.35, size=n_c),
        card_weight=rng.gamma(2.0, 1.0, size=n_c),
        trip_city=np.where(has_trip, dest, -1),
        trip_start=np.where(has_trip, trip_start, -1),
        trip_end=np.where(has_trip, trip_end, -1),
        merchant_id=merchant_id,
        merchant_city=city,
        merchant_mcc=mcc,
        merchant_lat=ref.CITY_LAT[city] + rng.uniform(-0.05, 0.05, size=n_m),
        merchant_lon=ref.CITY_LON[city] + rng.uniform(-0.05, 0.05, size=n_m),
        group_start=start,
        group_count=count,
    )
