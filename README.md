# Ledger Lens

**Payment reconciliation & fraud detection engine.** C++20 core, Python tooling.

> Work in progress. Built phase by phase; sections below fill in as each phase lands.

## Problem

A single card payment is recorded independently by the **merchant**, the **card network**
and the **bank** (issuer/acquirer settlement). These records routinely disagree: missing
records, amount mismatches, duplicates, late settlements and unsettled refunds. Ledger Lens:

1. Ingests transaction records from all three sources
2. Matches them (exact on transaction ID; fuzzy on card + amount tolerance + time window)
3. Classifies every break with a reason code
   (`MISSING_IN_BANK`, `MISSING_IN_MERCHANT`, `AMOUNT_MISMATCH`, `DUPLICATE`,
   `LATE_SETTLEMENT`, `REFUND_UNSETTLED`)
4. Scores every transaction for fraud risk (streaming rules + ML model)
5. Serves results through a REST API, a dashboard and a daily reconciliation report

## Architecture

_Diagram coming in a later phase._

## Repository layout

```
core/          C++20 matching + fraud-rule engine (CMake, GoogleTest, pybind11)
ledgerlens/    Python package: simulator, reference reconciler, ML, API
tests/         Python tests (pytest)
benchmarks/    Benchmark scripts and measured results
data/raw/      Local datasets (git-ignored)
docs/          Design notes
```

## Setup

Requirements: `git`, a C++20 compiler (GCC 11+ / Clang 14+), CMake 3.20+, Ninja (optional),
and [uv](https://docs.astral.sh/uv/).

```bash
# Python environment (uv installs Python 3.12 locally if needed)
uv sync
uv run pre-commit install

# Python tests
uv run pytest

# C++ build + tests
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Results

_Benchmarks and ML metrics will be added here with real measured numbers._

## Design decisions

_To be written._

## License

MIT, see [LICENSE](LICENSE).
