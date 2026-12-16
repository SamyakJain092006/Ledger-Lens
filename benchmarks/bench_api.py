"""End-to-end latency of POST /transactions/score against a live uvicorn server.

usage: uv run python benchmarks/bench_api.py   (needs models/fraud_model.joblib)
Sequential requests from one client over keep-alive HTTP on localhost.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

from ledgerlens.simulator import SimConfig, generate

ROOT = Path(__file__).resolve().parent.parent
PORT = 8799
N = 3000


def main() -> None:
    db = Path(tempfile.mkdtemp()) / "bench.db"
    env = os.environ | {"LEDGERLENS_DB_URL": f"sqlite:///{db}", "LEDGERLENS_LOG_LEVEL": "WARNING"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ledgerlens.api.app:app", "--port", str(PORT)],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        url = f"http://127.0.0.1:{PORT}"
        with httpx.Client(base_url=url, timeout=10) as c:
            for _ in range(100):
                try:
                    if c.get("/health").json()["fraud_model"]:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
            net = generate(SimConfig(n=N + 200, seed=99)).network.sort_values("auth_ts")
            cols = ["txn_id", "pan_token", "merchant_id", "mcc", "amount_minor", "currency",
                    "auth_ts", "lat", "lon"]  # fmt: skip
            rows = net[cols].to_dict("records")
            for r in rows[:200]:  # warm-up
                c.post("/transactions/score", json=r | {"txn_id": r["txn_id"] or None})
            lat = []
            for r in rows[200:]:
                t0 = time.perf_counter()
                resp = c.post("/transactions/score", json=r | {"txn_id": r["txn_id"] or None})
                lat.append((time.perf_counter() - t0) * 1000)
                resp.raise_for_status()
    finally:
        server.terminate()
        server.wait()
    ms = np.array(lat)
    res = {"requests": len(ms), "p50_ms": float(np.percentile(ms, 50)),
           "p99_ms": float(np.percentile(ms, 99)), "mean_ms": float(ms.mean())}  # fmt: skip
    (ROOT / "benchmarks" / "api_latency.json").write_text(json.dumps(res, indent=2) + "\n")
    print(res)


if __name__ == "__main__":
    main()
