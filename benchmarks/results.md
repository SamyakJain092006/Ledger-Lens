# Reconciliation benchmarks

Real measurements produced by `benchmarks/bench_recon.py`. Each cell is the median of 5 runs, each in a fresh process. Data: `ledgerlens generate --seed 42` (1.5% of each break type, 3% corrupted ids per source).

## Machine

| | |
|---|---|
| cpu | 13th Gen Intel(R) Core(TM) i5-13420H |
| logical_cpus | 12 |
| ram_gib | 15.3 |
| os | Linux 7.3.6-3-cachyos |
| compiler | c++ (GCC) 16.2.1 20261122 |
| cmake_build_type | Release |
| python | 3.12.15 |

## Modes

* **python**: pandas reference engine (`ledgerlens/recon/engine_py.py`).
* **cpp-binding**: C++ engine called from Python via pybind11. Time *includes* converting DataFrame columns to C++ and building result DataFrames.
* **cpp-native**: standalone `ledgerlens_recon` binary. Reconcile time is the engine only; it parses the CSVs itself (load time listed separately).

## Reconcile time in seconds (excludes CSV loading)

| Transactions | python | cpp-binding | cpp-native |
|---:|---:|---:|---:|
| 10,000 | 0.081 | 0.023 | 0.003 |
| 100,000 | 0.468 | 0.179 | 0.043 |
| 1,000,000 | 5.840 | 2.316 | 1.148 |

| Transactions | Speed-up cpp-native vs python | Speed-up cpp-binding vs python |
|---:|---:|---:|
| 10,000 | 24.6x | 3.5x |
| 100,000 | 11.0x | 2.6x |
| 1,000,000 | 5.1x | 2.5x |

## Throughput (transactions / second, reconcile step)

| Transactions | python | cpp-binding | cpp-native |
|---:|---:|---:|---:|
| 10,000 | 123,080 | 435,819 | 3,030,303 |
| 100,000 | 213,663 | 560,006 | 2,341,920 |
| 1,000,000 | 171,242 | 431,824 | 870,853 |

## Peak memory (max RSS of the whole process, MiB)

python and cpp-binding include pandas holding all three files; cpp-native holds them as C++ string vectors.

| Transactions | python | cpp-binding | cpp-native |
|---:|---:|---:|---:|
| 10,000 | 81 | 84 | 16 |
| 100,000 | 200 | 253 | 101 |
| 1,000,000 | 1,326 | 1,828 | 844 |

## Load time (CSV parsing of all 3 files, median seconds)

| Transactions | pandas `read_csv` | C++ loader |
|---:|---:|---:|
| 10,000 | 0.022 | 0.016 |
| 100,000 | 0.256 | 0.134 |
| 1,000,000 | 2.554 | 1.400 |

## Chart: reconcile time at 1,000,000 transactions (seconds, lower is better)

```mermaid
xychart-beta
    title "Reconcile 1,000,000 transactions (s)"
    x-axis ["python (pandas)", "cpp-binding", "cpp-native"]
    y-axis "seconds"
    bar [5.840, 2.316, 1.148]
```

## Notes

* All modes produce identical breaks (enforced by `tests/test_cpp_parity.py`).
* Expect run-to-run variation between sessions on a laptop CPU (turbo and thermal limits). Per-session min/max are in `results.json`. An earlier session on the same machine measured 8.03 s (python) and 1.01 s (cpp-native) at 1M transactions.
* In cpp-binding mode, the time beyond the engine itself is spent copying string columns across the Python/C++ boundary and building result DataFrames. At 1,000,000 rows the engine accounts for 46% of the binding time.
* python and cpp-native throughput drops from 100K to 1M rows, most likely because the hash tables outgrow the CPU caches (not profiled). cpp-binding throughput rises because its fixed per-call overhead is spread over more rows.

| Transactions | C++ engine time inside binding (ms) |
|---:|---:|
| 10,000 | 4.1 |
| 100,000 | 52.5 |
| 1,000,000 | 1054.7 |
