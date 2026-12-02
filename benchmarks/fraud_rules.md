# Fraud rule engine: latency and quality

Real measurements from `benchmarks/bench_fraud.py` (machine as in [results.md](results.md)).

## Per-transaction latency

| Path | Txns | p50 | p99 | p99.9 | Throughput |
|---|---:|---:|---:|---:|---:|
| C++ engine, native loop (`ledgerlens_fraud_bench`) | 1,000,000 | 0.65 µs | 1.85 µs | 4.11 µs | 1,377,414 txn/s |
| One `FraudEngine.score()` call from Python | 100,000 | 1.55 µs | 3.73 µs | 6.54 µs | |

Native latency is measured with `steady_clock` around each `score()` call, so it includes the timer's own overhead. The Python path includes pybind11 argument conversion and building the result dict.

## Detection quality vs injected fraud labels

Thresholds were chosen on seed 42; seed 7 is a held-out check.

| Seed | Txns | Fraud | Flagged | Precision | Recall | Recall VELOCITY | Recall IMPOSSIBLE_TRAVEL | Recall AMOUNT_SPIKE | Recall ODD_HOURS_NEW_MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 200,000 | 2,000 | 5,062 | 0.308 | 0.778 | 0.836 | 0.998 | 0.498 | 0.810 |
| 7 | 200,000 | 2,000 | 5,042 | 0.308 | 0.775 | 0.837 | 0.995 | 0.488 | 0.807 |

## Individual rules (seed 7, held out)

| Rule | Fires | Precision when it fires |
|---|---:|---:|
| `VELOCITY` | 669 | 0.873 |
| `IMPOSSIBLE_TRAVEL` | 453 | 0.883 |
| `AMOUNT_SPIKE` | 5,751 | 0.087 |
| `NEW_MCC` | 29,570 | 0.023 |
| `ODD_HOURS` | 2,880 | 0.177 |

Reading this: velocity and impossible travel are precise on their own. Amount spikes, new merchant categories and odd hours are weak signals (legit flights and hotels look like spikes), so they only flag in combination. The ML model (Phase 6) uses all of these as features to recover precision.
