# Ledger Lens

**Payment reconciliation & fraud detection engine.** C++20 core (matching engine and
streaming fraud rules, exposed to Python with pybind11), a scikit-learn fraud model, a
FastAPI service and a dashboard.

**Live demo** · [Dashboard](https://ledger-lens-ashy.vercel.app/dashboard) · [API docs](https://ledger-lens-ashy.vercel.app/docs)

The hosted demo uses temporary SQLite storage. Saved reports and scores can disappear
when Vercel replaces the instance.

![Dashboard](docs/dashboard.png)

## The problem

One card payment is recorded independently by three parties: the **merchant** (its POS
ledger), the **card network** (the authorization log) and the **bank** (the settlement
file, which records when money actually moved). These records routinely disagree:
a settlement never arrives, an amount changes, a row is posted twice, a refund is never
paid back. Finding and explaining those disagreements is **reconciliation**.

At the same time, every authorization has to be scored for fraud within milliseconds.

Ledger Lens:

1. **Ingests** the three source files.
2. **Matches** them: exact on `txn_id`, fuzzy on card + merchant + amount tolerance + time
   window when the id is blank or garbled.
3. **Classifies** every break with a reason code: `MISSING_IN_BANK`,
   `MISSING_IN_MERCHANT`, `AMOUNT_MISMATCH`, `DUPLICATE`, `LATE_SETTLEMENT`,
   `REFUND_UNSETTLED` (plus `MISSING_IN_NETWORK` for orphans), with the amount at risk.
4. **Scores** every transaction for fraud: streaming rules in C++ (velocity, impossible
   travel, amount spike, new merchant category, odd hours) and an ML model
   (Isolation Forest + gradient boosting) stacked into one score and a decision.
5. **Serves** it all through a REST API, a dashboard and a daily reconciliation report.

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        M[merchant_ledger.csv]
        N[network_log.csv]
        B[bank_settlement.csv]
    end
    subgraph Core["C++20 core (pybind11: ledgerlens._core)"]
        R["Reconciliation engine<br/>hash index + bucketed fuzzy match"]
        F["Streaming fraud rules<br/>per-card state, µs latency"]
    end
    subgraph Python["Python (ledgerlens)"]
        PY["pandas reference engine<br/>(parity-tested baseline)"]
        ML["ML model<br/>Isolation Forest + GBM + stacker"]
        API["FastAPI service"]
        DB[("SQLite / PostgreSQL")]
        UI["Dashboard (/dashboard)"]
    end
    SIM["Simulator<br/>truth set + injected breaks + fraud"] --> Sources
    Sources --> API
    API --> R --> API
    API -. same results .-> PY
    TX["POST /transactions/score"] --> API
    API --> F --> ML --> API
    API <--> DB
    UI --> API
```

| Component | Where | What it does |
|---|---|---|
| Simulator | `ledgerlens/simulator/` | Seeded truth set (cards, merchants with MCCs, 17 cities, 8 currencies, refunds), derives the 3 source views, injects breaks, corrupted ids and labelled fraud. 1M transactions generated in ~6 s (plus ~20 s writing CSVs) |
| Reference reconciler | `ledgerlens/recon/engine_py.py` | pandas implementation; the readable spec and the benchmark baseline |
| C++ reconciler | `core/src/recon.cpp` | Same algorithm, hash maps + string interning + `(card, merchant, type, ts/window)` buckets |
| C++ fraud rules | `core/src/fraud.cpp` | Sliding-window velocity, haversine impossible travel, rolling z-score, new MCC, odd hours; human-readable reasons |
| ML model | `ledgerlens/fraud/` | Features from the rule engine; time-based split; IF + HistGradientBoosting + logistic stacker |
| API + storage | `ledgerlens/api/`, `ledgerlens/storage.py` | FastAPI, Pydantic validation, SQLAlchemy Core (SQLite default, Postgres via env var) |
| Dashboard | `ledgerlens/api/static/dashboard.html` | One HTML file, inline SVG charts, no build step, light/dark |

## How it works

### Reconciliation (identical in Python and C++)

1. **Dedupe** each source: a repeated non-empty `txn_id` is a `DUPLICATE`; the first copy
   (by ref order) is kept.
2. **Exact match** merchant→network and bank→network on `txn_id` (hash lookup).
3. **Fuzzy match** the leftovers. A candidate shares `(pan_token, merchant_id, txn_type)`,
   is within 120 s, and its amount is within max(1.00, 20%). Greedy one-to-one: each left
   row in ref order takes the free candidate with the smallest amount difference, then
   smallest time difference. In C++, candidates are indexed by
   `(card, merchant, type, auth_ts / 120)`, so a lookup scans 3 buckets instead of all rows.
4. **Classify** every network row (the anchor), and report amount at risk (the full amount,
   or just the difference for `AMOUNT_MISMATCH`).

Only integer arithmetic is used (amounts in minor units, tolerances in basis points), so
the C++ and pandas engines produce **bit-identical** results. `tests/test_cpp_parity.py`
checks this across seeds, heavy id corruption, tolerance settings, shuffled input and
empty input.

### Fraud scoring

* **Rules (C++, streaming):** per-card state in a hash map. Velocity is a deque of
  timestamps in a 10-minute window. Impossible travel is the haversine distance over
  elapsed time vs 900 km/h, with an exemption for the genuine cardholder's next purchase
  back home after a fraudulent far-away one. The amount z-score uses a rolling window of the
  last 50 amounts per currency (O(1) updates with running sums). Rules combine as
  `1 − Π(1 − wᵢ)`: velocity or impossible travel flag on their own; weak signals (amount
  spike, new MCC, odd hours) only flag in combination.
* **ML:** rule outputs become features, plus amount, hour and MCC. Time-based split
  (train 60% / validation 15% / test 25%). Gradient boosting is trained with and without
  balanced class weights, and the better one on validation PR-AUC is kept. A logistic
  stacker combines rules + Isolation Forest + GBM, and the threshold maximises F1 on
  validation. The test slice is used once.
* **Decision:** `DECLINE` if the stacked score crosses the threshold, `REVIEW` if only the
  rules object, else `APPROVE`. Every decision returns its reasons, for example
  `IMPOSSIBLE_TRAVEL: 1148 km in 20 min (3445 km/h)`.

## Results

All numbers below are real measurements from the scripts in `benchmarks/`, on an
**Intel Core i5-13420H (12 logical CPUs), 15 GiB RAM, Linux 7.3 (CachyOS), GCC 16.2, -O3
Release, Python 3.12**. Full tables: [benchmarks/results.md](benchmarks/results.md),
[benchmarks/fraud_rules.md](benchmarks/fraud_rules.md),
[benchmarks/ml_results.md](benchmarks/ml_results.md).

### Reconciliation speed (median of 5 runs, reconcile step only)

| Transactions | pandas | C++ via pybind11 | C++ native | Native speed-up |
|---:|---:|---:|---:|---:|
| 10,000 | 0.081 s | 0.023 s | 0.003 s | 24.6× |
| 100,000 | 0.468 s | 0.179 s | 0.043 s | 11.0× |
| 1,000,000 | 5.840 s | 2.316 s | 1.148 s | 5.1× |

Peak memory at 1M: 1,326 MiB (pandas) vs 844 MiB (C++ native). In the pybind11 mode,
about half the time goes to copying string columns across the language boundary. Expect
session-to-session variation on a laptop CPU: an earlier session on the same machine
measured 8.03 s (pandas) and 1.01 s (native) at 1M.

### Reconciliation accuracy vs injected ground truth

Precision and recall are **1.000 for every break type** (1,500 injected per type at 100K
transactions, with ~11,700 fuzzy-matched pairs, all correct). They stay at 1.000 with 25%
of ids corrupted (~85,000 fuzzy-matched pairs). Caveat: the breaks are synthetic and cleanly separable,
so real data would be harder.

### Fraud rules (C++)

| | p50 | p99 | Throughput |
|---|---:|---:|---:|
| Native loop, 1M transactions | 0.65 µs | 1.85 µs | 1.38M txn/s |
| One call from Python | 1.55 µs | 3.73 µs | |

Rules alone, held-out seed: precision 0.308, recall 0.775 (impossible travel 0.995,
velocity 0.837, account takeover 0.807, amount spike 0.488).

### ML model (300K synthetic transactions, test = last 25% in time, 1.12% fraud)

| Model | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Rules only | 0.622 | 0.461 | 0.821 | 0.590 |
| Isolation Forest (unsupervised) | 0.678 | 0.687 | 0.693 | 0.690 |
| Gradient boosting | 0.941 | 0.926 | 0.792 | 0.854 |
| **Stacked (rules + IF + GBM)** | **0.943** | **0.921** | **0.801** | **0.857** |

Accuracy is not reported as a headline metric because it misleads here: predicting
"legit" for everything already scores 98.88%. Stacking adds little over GBM alone. The
model is weakest on amount spikes (recall 0.335 vs 0.549 for the rules), because
legitimate flights and hotels look like spikes. The Kaggle credit-card dataset is
supported (see below), but those numbers aren't included because the file isn't in the
repo.

### API

`POST /transactions/score` end to end over HTTP (uvicorn, SQLite write included, 3,000
sequential requests): **p50 21.8 ms, p99 41.1 ms**. The C++ rules take ~1 µs of this;
the rest is scikit-learn inference on a single row plus HTTP and DB overhead.

## Run it

Requirements: Linux (tested; macOS should work but is untested), a C++20 compiler (GCC 11+ / Clang 14+), CMake ≥ 3.20,
Ninja, [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SamyakJain092006/Ledger-Lens.git && cd Ledger-Lens
make setup          # uv sync, pre-commit hooks, build C++ core + Python module
make test           # 37 GoogleTest + 104 pytest tests
make data           # 100K synthetic transactions -> data/generated/
make reconcile      # report with precision/recall vs ground truth -> reports/latest/
make train          # ML model -> models/fraud_model.joblib, benchmarks/ml_results.md
make demo           # fill data/ledgerlens.db for the dashboard
make run            # API + dashboard: http://127.0.0.1:8000/dashboard, docs at /docs
make bench          # re-run the benchmarks
```

Or with Docker: `docker compose up --build` (SQLite API on :8000), or
`docker compose --profile postgres up --build` to also start PostgreSQL with a second API
on :8001.

### API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/transactions/score` | Score one authorization (rules + ML), returns decision and reasons |
| `POST` | `/reconcile` | Upload the 3 CSV files (multipart), run reconciliation, store results |
| `GET` | `/reports/{date}` | Daily reconciliation report (`YYYY-MM-DD`, or `ALL`) |
| `GET` | `/breaks?type=&source=&date=` | Filterable, paginated breaks |
| `GET` | `/runs`, `/transactions/scored`, `/transactions/score-histogram` | History for the dashboard |
| `GET` | `/health` | DB, C++ engine and model status |

Configuration via environment variables: `LEDGERLENS_DB_URL`, `LEDGERLENS_MODEL_PATH`,
`LEDGERLENS_ENGINE` (`auto`/`cpp`/`python`), `LEDGERLENS_LOG_LEVEL`,
`LEDGERLENS_LOG_JSON`, `LEDGERLENS_MAX_UPLOAD_MB`. Logs are one JSON object per line.

### Kaggle dataset (optional)

Download `creditcard.csv` from
[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
put it at `data/raw/creditcard.csv` and run `make train`. A second model is trained and
reported on it. Data files are never committed (`.gitignore`).

## Design decisions & trade-offs

* **Money as integer minor units.** Floats can't represent 0.10 exactly, and summing
  millions of them drifts. Tolerances are basis points with floor division, which is also
  what makes the two engines bit-identical.
* **pandas first, then C++.** The pandas engine is the readable specification and the
  test oracle; the C++ engine must match it exactly. This caught real bugs, such as dtype
  drift on empty inputs.
* **Results cross the pybind11 boundary as row indices,** not strings: numpy arrays of
  `int64` instead of millions of Python `str` objects. Inputs still cross as strings,
  which is why the binding mode is 2× slower than native. An Arrow-based zero-copy
  interface is the next step.
* **The network log is the anchor.** It sees every authorization, so the other two
  sources are matched to it, and orphans in merchant/bank become `MISSING_IN_NETWORK`.
* **Greedy fuzzy matching** (not optimal bipartite assignment). It's deterministic,
  O(n · bucket size) and explainable; ordering by amount difference, then time difference,
  resolves the realistic collisions (card-testing bursts).
* **Time-based ML split.** A random split leaks each card's future into training.
  Thresholds are tuned on validation only; the test slice is touched once.
* **Simulator honesty.** An early version let only fraudsters use risky merchant
  categories, and the model learned that shortcut (MCC permutation importance: 0.60 PR-AUC). The
  fix and the lower, realistic numbers are both in the git history.
* **Streaming rule state lives in-process,** guarded by a lock. That's fine for one API
  worker. Several workers need shared state, which is the main thing to change for
  production (see below).

## Limitations

* All headline results are on synthetic data designed with the same signals the features
  measure, so they're an upper bound. Real traffic is messier.
* The Docker image and the PostgreSQL path are written and configured, and CI builds and
  health-checks the image. They were **not** run on the development machine (no Docker
  installed).
* The simulator treats every city's local time as UTC and does no FX conversion; amounts
  at risk in USD use illustrative static rates.

## Future work

* **Kafka streaming:** consume authorizations and settlement events from topics,
  partitioned by card token so each card's rule state lives on exactly one consumer.
* **Idempotency:** idempotency keys on `/transactions/score` and `/reconcile`, so retries
  never double-count, which payments APIs require.
* **Message formats:** ingest ISO 8583 authorization messages and ISO 20022 (`camt.053` /
  `pacs.008`) settlement statements instead of CSV.
* **Faster inference:** compile the trees (ONNX / Treelite) or move GBM inference into
  C++ to bring API latency from ~20 ms toward the rule engine's microseconds.
* **Shared rule state** (Redis or a state store) for horizontally scaled API workers.
* **Arrow / zero-copy** input to the C++ engine.

## Repository layout

```
core/               C++20: include/, src/ (recon, fraud, csv), tests/ (GoogleTest),
                    tools/ (ledgerlens_recon, ledgerlens_fraud_bench), python/ (pybind11)
ledgerlens/         simulator/, recon/, fraud/, api/, storage.py, config.py, cli.py
tests/              pytest (simulator, recon, C++ parity, rules, model, API)
benchmarks/         benchmark scripts and measured results (*.md / *.json)
docs/schema.md      payment lifecycle, fields, break codes, fraud patterns
```

## License

MIT, see [LICENSE](LICENSE).
