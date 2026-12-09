"""Populate the database with a reconciliation run and scored transactions, so the
dashboard and API have something to show: `ledgerlens demo`."""

from __future__ import annotations

import time

from ledgerlens.config import Settings
from ledgerlens.recon import Sources, engine_cpp, reconcile
from ledgerlens.recon.report import build_report
from ledgerlens.simulator import SimConfig, generate
from ledgerlens.storage import Store


def run_demo(n: int, seed: int, settings: Settings) -> dict:
    sim = generate(SimConfig(n=n, seed=seed))
    sources = Sources(sim.merchant, sim.network, sim.bank)
    store = Store(settings.db_url)

    engine = "cpp" if engine_cpp.available() and settings.engine != "python" else "python"
    t0 = time.perf_counter()
    result = reconcile(sources, engine=engine)
    elapsed = (time.perf_counter() - t0) * 1000
    report = build_report(sources, result)
    daily = {d["date"]: build_report(sources, result, date=d["date"]) for d in report["by_day"]}
    run_id = store.save_run(engine, report, daily, result.breaks, elapsed)

    scored = 0
    if engine_cpp.available():
        from ledgerlens.fraud.service import ScoringService

        svc = ScoringService(settings.model_path)
        net = sim.network.sort_values(["auth_ts", "network_ref"], kind="stable")
        res = svc.score_batch(net)
        cols = ["txn_id", "pan_token", "merchant_id", "mcc", "amount_minor", "currency", "auth_ts"]
        rows = net[cols].join(res).to_dict("records")
        for r in rows:
            r["txn_id"] = r["txn_id"] or None
            r["ml_probability"] = (
                None if r["ml_probability"] is None else float(r["ml_probability"])
            )
        scored = store.save_scored_many(rows)
    return {"run_id": run_id, "engine": engine, "breaks": len(result.breaks), "scored": scored,
            "decisions": store.decision_counts()}  # fmt: skip
