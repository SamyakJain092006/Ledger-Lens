# Fraud rule engine: latency and quality

Real measurements from `benchmarks/bench_fraud.py` (machine as in [results.md](results.md)).

## Per-transaction latency

| Path | Txns | p50 | p99 | p99.9 | Throughput |
|---|---:|---:|---:|---:|---:|
| C++ engine, native loop (`ledgerlens_fraud_bench`) | 1,000,000 | 0.56 µs | 1.50 µs | 3.28 µs | 1,591,839 txn/s |
| One `FraudEngine.score()` call from Python | 100,000 | 1.26 µs | 2.40 µs | 4.21 µs | |

Native latency is measured with `steady_clock` around each `score()` call, so it includes the timer's own overhead. The Python path includes pybind11 argument conversion and building the result dict.

## Detection quality vs injected fraud labels

Thresholds were chosen on seed 42; seed 7 is a held-out check.

| Seed | Txns | Fraud | Flagged | Precision | Recall | Recall VELOCITY | Recall IMPOSSIBLE_TRAVEL | Recall AMOUNT_SPIKE | Recall ODD_HOURS_NEW_MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 200,000 | 2,000 | 4,641 | 0.340 | 0.789 | 0.839 | 0.998 | 0.540 | 0.805 |
| 7 | 200,000 | 2,000 | 4,643 | 0.335 | 0.777 | 0.837 | 0.995 | 0.508 | 0.790 |

## Individual rules (seed 7, held out)

| Rule | Fires | Precision when it fires |
|---|---:|---:|
| `VELOCITY` | 669 | 0.873 |
| `IMPOSSIBLE_TRAVEL` | 453 | 0.883 |
| `AMOUNT_SPIKE` | 5,533 | 0.089 |
| `NEW_MCC` | 28,067 | 0.024 |
| `ODD_HOURS` | 2,880 | 0.177 |

Reading this: velocity and impossible travel are precise on their own. Amount spikes, new merchant categories and odd hours are weak signals (legit flights and hotels look like spikes), so they only flag in combination. The ML model (Phase 6) uses all of these as features to recover precision.
