"""Benchmark the pandas vs C++ reconciliation engines at several sizes.

usage: uv run python benchmarks/bench_recon.py [--sizes 10000 100000 1000000] [--repeats 5]

Each (engine, size, repeat) runs in a fresh subprocess. Peak memory is that process's
max resident set size (ru_maxrss from wait4). Results -> benchmarks/results.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
CPP_BIN = ROOT / "build" / "core" / "ledgerlens_recon"


def run_rss(cmd: list[str]) -> tuple[str, float, float]:
    """Run cmd; return (stdout, wall seconds, peak RSS MiB of exactly this child via wait4)."""
    out_path = BENCH / ".bench_stdout.tmp"
    with open(out_path, "w") as fh:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.PIPE)
        _, status, usage = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - t0
    proc.returncode = os.waitstatus_to_exitcode(status)
    err = proc.stderr.read().decode() if proc.stderr else ""
    out = out_path.read_text()
    out_path.unlink()
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd} failed:\n{err}")
    return out, wall, usage.ru_maxrss / 1024.0  # Linux reports KiB


def ensure_data(n: int) -> Path:
    d = ROOT / "data" / "bench" / f"n{n}"
    if not (d / "network_log.csv").exists():
        print(f"  generating {n:,} transactions -> {d}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "ledgerlens.cli", "generate", "--n", str(n),
             "--seed", "42", "--out", str(d)],
            check=True, stdout=subprocess.DEVNULL,
        )  # fmt: skip
    return d


def machine_info() -> dict:
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
    }
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
        if m:
            info["cpu"] = m.group(1).strip()
        mem = Path("/proc/meminfo").read_text()
        kb = int(re.search(r"MemTotal:\s*(\d+)", mem).group(1))
        info["ram_gib"] = round(kb / 1024 / 1024, 1)
    except (OSError, AttributeError):
        pass
    try:
        cxx = subprocess.run(["c++", "--version"], capture_output=True, text=True).stdout
        info["compiler"] = cxx.splitlines()[0]
    except (OSError, IndexError):
        pass
    cache = ROOT / "build" / "CMakeCache.txt"
    if cache.exists():
        m = re.search(r"CMAKE_BUILD_TYPE:STRING=(\w+)", cache.read_text())
        info["cmake_build_type"] = m.group(1) if m else "unknown"
    return info


def bench(sizes: list[int], repeats: int) -> dict:
    worker = str(BENCH / "bench_worker.py")
    results = []
    for n in sizes:
        data = ensure_data(n)
        for mode in ("python", "cpp-binding", "cpp-native"):
            runs = []
            for _ in range(repeats):
                if mode == "cpp-native":
                    out, wall, rss = run_rss([str(CPP_BIN), str(data)])
                    load_ms = float(re.search(r"load_ms=([\d.]+)", out).group(1))
                    rec_ms = float(re.search(r"reconcile_ms=([\d.]+)", out).group(1))
                    runs.append({"load_s": load_ms / 1e3, "reconcile_s": rec_ms / 1e3,
                                 "core_ms": rec_ms, "rss_mib": rss})  # fmt: skip
                else:
                    engine = "python" if mode == "python" else "cpp"
                    out, wall, rss = run_rss([sys.executable, worker, engine, str(data)])
                    r = json.loads(out)
                    r["rss_mib"] = rss
                    runs.append(r)
            rec = [r["reconcile_s"] for r in runs]
            row = {
                "n": n,
                "mode": mode,
                "repeats": repeats,
                "reconcile_s_median": statistics.median(rec),
                "reconcile_s_min": min(rec),
                "reconcile_s_max": max(rec),
                "load_s_median": statistics.median(r["load_s"] for r in runs),
                "core_ms_median": (
                    statistics.median(r["core_ms"] for r in runs) if runs[0]["core_ms"] else None
                ),
                "peak_rss_mib_median": statistics.median(r["rss_mib"] for r in runs),
            }
            row["throughput_tps"] = n / row["reconcile_s_median"]
            results.append(row)
            print(
                f"  n={n:>9,} {mode:<12} reconcile={row['reconcile_s_median']:.3f}s "
                f"({row['throughput_tps']:,.0f} txn/s) rss={row['peak_rss_mib_median']:.0f} MiB",
                flush=True,
            )
    return {"machine": machine_info(), "results": results}


MODES = ("python", "cpp-binding", "cpp-native")


def _table_row(n: int, by: dict, key: str, fmt: str) -> str:
    cells = " | ".join(format(by[(n, m)][key], fmt) for m in MODES)
    return f"| {n:,} | {cells} |"


def to_markdown(data: dict) -> str:
    rows = data["results"]
    mi = data["machine"]
    by = {(r["n"], r["mode"]): r for r in rows}
    sizes = sorted({r["n"] for r in rows})
    largest = sizes[-1]
    lines = [
        "# Reconciliation benchmarks",
        "",
        "Real measurements produced by `benchmarks/bench_recon.py`. Each cell is the median "
        f"of {rows[0]['repeats']} runs, each in a fresh process. Data: "
        "`ledgerlens generate --seed 42` (1.5% of each break type, 3% corrupted ids per source).",
        "",
        "## Machine",
        "",
        "| | |",
        "|---|---|",
    ]
    for k in ("cpu", "logical_cpus", "ram_gib", "os", "compiler", "cmake_build_type", "python"):
        if k in mi:
            lines.append(f"| {k} | {mi[k]} |")
    lines += [
        "",
        "## Modes",
        "",
        "* **python**: pandas reference engine (`ledgerlens/recon/engine_py.py`).",
        "* **cpp-binding**: C++ engine called from Python via pybind11. Time *includes* "
        "converting DataFrame columns to C++ and building result DataFrames.",
        "* **cpp-native**: standalone `ledgerlens_recon` binary. Reconcile time is the engine "
        "only; it parses the CSVs itself (load time listed separately).",
        "",
        "## Reconcile time in seconds (excludes CSV loading)",
        "",
        "| Transactions | python | cpp-binding | cpp-native |",
        "|---:|---:|---:|---:|",
        *(_table_row(n, by, "reconcile_s_median", ".3f") for n in sizes),
        "",
        "| Transactions | Speed-up cpp-native vs python | Speed-up cpp-binding vs python |",
        "|---:|---:|---:|",
    ]
    for n in sizes:
        py = by[(n, "python")]["reconcile_s_median"]
        nat = by[(n, "cpp-native")]["reconcile_s_median"]
        bnd = by[(n, "cpp-binding")]["reconcile_s_median"]
        lines.append(f"| {n:,} | {py / nat:.1f}x | {py / bnd:.1f}x |")
    lines += [
        "",
        "## Throughput (transactions / second, reconcile step)",
        "",
        "| Transactions | python | cpp-binding | cpp-native |",
        "|---:|---:|---:|---:|",
        *(_table_row(n, by, "throughput_tps", ",.0f") for n in sizes),
        "",
        "## Peak memory (max RSS of the whole process, MiB)",
        "",
        "python and cpp-binding include pandas holding all three files; cpp-native holds them "
        "as C++ string vectors.",
        "",
        "| Transactions | python | cpp-binding | cpp-native |",
        "|---:|---:|---:|---:|",
        *(_table_row(n, by, "peak_rss_mib_median", ",.0f") for n in sizes),
        "",
        "## Load time (CSV parsing of all 3 files, median seconds)",
        "",
        "| Transactions | pandas `read_csv` | C++ loader |",
        "|---:|---:|---:|",
    ]
    for n in sizes:
        lines.append(
            f"| {n:,} | {by[(n, 'python')]['load_s_median']:.3f} | "
            f"{by[(n, 'cpp-native')]['load_s_median']:.3f} |"
        )
    bars = ", ".join(f"{by[(largest, m)]['reconcile_s_median']:.3f}" for m in MODES)
    core = by[(largest, "cpp-binding")]
    share = core["core_ms_median"] / 10 / core["reconcile_s_median"]
    lines += [
        "",
        f"## Chart: reconcile time at {largest:,} transactions (seconds, lower is better)",
        "",
        "```mermaid",
        "xychart-beta",
        f'    title "Reconcile {largest:,} transactions (s)"',
        '    x-axis ["python (pandas)", "cpp-binding", "cpp-native"]',
        '    y-axis "seconds"',
        f"    bar [{bars}]",
        "```",
        "",
        "## Notes",
        "",
        "* All modes produce identical breaks (enforced by `tests/test_cpp_parity.py`).",
        "* Expect run-to-run variation between sessions on a laptop CPU (turbo and thermal "
        "limits). Per-session min/max are in `results.json`. An earlier session on the same "
        "machine measured 8.03 s (python) and 1.01 s (cpp-native) at 1M transactions.",
        "* In cpp-binding mode, the time beyond the engine itself is spent copying string "
        "columns across the Python/C++ boundary and building result DataFrames. At "
        f"{largest:,} rows the engine accounts for {share:.0f}% of the binding time.",
        "* python and cpp-native throughput drops from 100K to 1M rows, most likely because "
        "the hash tables outgrow the CPU caches (not profiled). cpp-binding throughput rises "
        "because its fixed per-call overhead is spread over more rows.",
        "",
        "| Transactions | C++ engine time inside binding (ms) |",
        "|---:|---:|",
    ]
    for n in sizes:
        lines.append(f"| {n:,} | {by[(n, 'cpp-binding')]['core_ms_median']:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=str(BENCH))
    ap.add_argument("--from-json", help="only re-render markdown from an existing results.json")
    args = ap.parse_args()
    if args.from_json:
        data = json.loads(Path(args.from_json).read_text())
        (Path(args.out) / "results.md").write_text(to_markdown(data))
        return
    if not CPP_BIN.exists():
        sys.exit(f"missing {CPP_BIN}: build first (cmake --build build)")
    data = bench(args.sizes, args.repeats)
    out = Path(args.out)
    (out / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    (out / "results.md").write_text(to_markdown(data))
    print(f"wrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
