"""Latency and quality of the streaming fraud-rule engine.

usage: uv run python benchmarks/bench_fraud.py
Writes benchmarks/fraud_rules.{json,md}. Needs the C++ build (build/ + ledgerlens/_core).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ledgerlens.fraud.rules import RULE_NAMES, new_engine, score_frame
from ledgerlens.simulator import SimConfig, generate

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
TOOL = ROOT / "build" / "core" / "ledgerlens_fraud_bench"
sys.path.insert(0, str(BENCH))
from bench_recon import ensure_data, machine_info  # noqa: E402

FRAUD_TYPES = ["VELOCITY", "IMPOSSIBLE_TRAVEL", "AMOUNT_SPIKE", "ODD_HOURS_NEW_MCC"]


def native_latency(n: int) -> dict:
    data = ensure_data(n)
    out = subprocess.run(
        [str(TOOL), str(data / "network_log.csv")], check=True, capture_output=True, text=True
    ).stdout
    vals = dict(re.findall(r"(\w+)=([\d.]+)", out))
    return {k: float(v) for k, v in vals.items()}


def python_call_latency(n: int, seed: int = 42) -> dict:
    """Per-call latency of FraudEngine.score() from Python (one txn per call)."""
    r = generate(SimConfig(n=n, seed=seed))
    net = r.network.sort_values("auth_ts", kind="stable")
    cols = [net[c].tolist() for c in ("pan_token", "mcc", "amount_minor", "currency",
                                      "auth_ts", "lat", "lon")]  # fmt: skip
    eng = new_engine()
    lat = np.empty(len(net))
    for i, args in enumerate(zip(*cols, strict=True)):
        t0 = time.perf_counter_ns()
        eng.score(*args)
        lat[i] = time.perf_counter_ns() - t0
    us = lat / 1000
    return {
        "txns": len(net),
        "p50_us": float(np.percentile(us, 50)),
        "p99_us": float(np.percentile(us, 99)),
        "p999_us": float(np.percentile(us, 99.9)),
    }


def quality(n: int, seed: int) -> dict:
    r = generate(SimConfig(n=n, seed=seed))
    net = r.network
    rm = r.refmap[r.refmap["source"] == "network"].set_index("ref")["txn_id"]
    lab = r.labels.set_index("txn_id").loc[rm.loc[net["network_ref"]].to_numpy()]
    y = lab["is_fraud"].to_numpy() == 1
    ft = lab["fraud_type"].to_numpy()
    sc = score_frame(net)
    f = sc["rule_flagged"].to_numpy()
    tp = int((f & y).sum())
    res = {
        "seed": seed,
        "txns": len(net),
        "fraud": int(y.sum()),
        "flagged": int(f.sum()),
        "precision": tp / max(int(f.sum()), 1),
        "recall": tp / max(int(y.sum()), 1),
        "recall_by_type": {t: float(f[ft == t].mean()) for t in FRAUD_TYPES},
        "rules": {},
    }
    for name in RULE_NAMES:
        fired = sc[f"rule_{name.lower()}"].to_numpy()
        res["rules"][name] = {
            "fires": int(fired.sum()),
            "precision": float((fired & y).sum() / max(int(fired.sum()), 1)),
        }
    return res


def to_markdown(d: dict) -> str:
    nat, py = d["native"], d["python_call"]
    lines = [
        "# Fraud rule engine: latency and quality",
        "",
        "Real measurements from `benchmarks/bench_fraud.py` (machine as in "
        "[results.md](results.md)).",
        "",
        "## Per-transaction latency",
        "",
        "| Path | Txns | p50 | p99 | p99.9 | Throughput |",
        "|---|---:|---:|---:|---:|---:|",
        f"| C++ engine, native loop (`ledgerlens_fraud_bench`) | {int(nat['txns']):,} | "
        f"{nat['p50_us']:.2f} µs | {nat['p99_us']:.2f} µs | {nat['p999_us']:.2f} µs | "
        f"{nat['throughput_tps']:,.0f} txn/s |",
        f"| One `FraudEngine.score()` call from Python | {py['txns']:,} | {py['p50_us']:.2f} µs "
        f"| {py['p99_us']:.2f} µs | {py['p999_us']:.2f} µs | |",
        "",
        "Native latency is measured with `steady_clock` around each `score()` call, so "
        "it includes the timer's own overhead. The Python path includes pybind11 argument "
        "conversion and building the result dict.",
        "",
        "## Detection quality vs injected fraud labels",
        "",
        "Thresholds were chosen on seed 42; seed 7 is a held-out check.",
        "",
        "| Seed | Txns | Fraud | Flagged | Precision | Recall | "
        + " | ".join(f"Recall {t}" for t in FRAUD_TYPES)
        + " |",
        "|---|---:|---:|---:|---:|---:|" + "---:|" * len(FRAUD_TYPES),
    ]
    for q in d["quality"]:
        lines.append(
            f"| {q['seed']} | {q['txns']:,} | {q['fraud']:,} | {q['flagged']:,} | "
            f"{q['precision']:.3f} | {q['recall']:.3f} | "
            + " | ".join(f"{q['recall_by_type'][t]:.3f}" for t in FRAUD_TYPES)
            + " |"
        )
    lines += [
        "",
        "## Individual rules (seed 7, held out)",
        "",
        "| Rule | Fires | Precision when it fires |",
        "|---|---:|---:|",
    ]
    held = d["quality"][-1]
    for name, v in held["rules"].items():
        lines.append(f"| `{name}` | {v['fires']:,} | {v['precision']:.3f} |")
    lines += [
        "",
        "Reading this: velocity and impossible travel are precise on their own. "
        "Amount spikes, new merchant categories and odd hours are weak signals (legit "
        "flights and hotels look like spikes), so they only flag in combination. The "
        "ML model (Phase 6) uses all of these as features to recover precision.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    if not TOOL.exists():
        sys.exit(f"missing {TOOL}: build first")
    print("native latency (1M)...", flush=True)
    native = native_latency(1_000_000)
    print(native, flush=True)
    print("python per-call latency (100K)...", flush=True)
    py = python_call_latency(100_000)
    print(py, flush=True)
    qual = [quality(200_000, 42), quality(200_000, 7)]
    for q in qual:
        print({k: q[k] for k in ("seed", "precision", "recall")}, flush=True)
    data = {"machine": machine_info(), "native": native, "python_call": py, "quality": qual}
    (BENCH / "fraud_rules.json").write_text(json.dumps(data, indent=2) + "\n")
    (BENCH / "fraud_rules.md").write_text(to_markdown(data))
    print("wrote benchmarks/fraud_rules.md")


if __name__ == "__main__":
    main()
