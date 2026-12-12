"""FastAPI service: real-time fraud scoring, reconciliation runs, reports and breaks.

Run:  uv run uvicorn ledgerlens.api.app:app --reload     (docs at http://127.0.0.1:8000/docs)
"""

from __future__ import annotations

import io
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse

from ledgerlens import __version__
from ledgerlens.api.schemas import (
    BreaksPage,
    HealthOut,
    HistogramOut,
    ReconcileOut,
    ReportOut,
    RunOut,
    ScoredTxnOut,
    ScoreOut,
    TransactionIn,
)
from ledgerlens.config import Settings
from ledgerlens.logging_setup import configure_logging
from ledgerlens.recon import ReconConfig, Sources, engine_cpp, reconcile
from ledgerlens.recon.common import read_source_csv
from ledgerlens.recon.report import build_report
from ledgerlens.schema import BreakType, Source
from ledgerlens.storage import Store

log = logging.getLogger("ledgerlens.api")
DASHBOARD = Path(__file__).parent / "static" / "dashboard.html"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def get_store(request: Request) -> Store:
    return request.app.state.store


# Module level so FastAPI can resolve it from string annotations.
StoreDep = Annotated[Store, Depends(get_store)]


def _pick_engine(setting: str) -> str:
    if setting == "auto":
        return "cpp" if engine_cpp.available() else "python"
    if setting == "cpp" and not engine_cpp.available():
        raise RuntimeError("LEDGERLENS_ENGINE=cpp but the C++ module is not built")
    return setting


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.store = Store(settings.db_url)
        app.state.recon_engine = _pick_engine(settings.engine)
        app.state.scorer = None
        if engine_cpp.available():
            from ledgerlens.fraud.service import ScoringService

            app.state.scorer = ScoringService(settings.model_path)
        log.info("api started", extra={"engine": app.state.recon_engine, "db": settings.db_url})
        yield
        app.state.store.engine.dispose()

    app = FastAPI(
        title="Ledger Lens",
        version=__version__,
        description=(
            "Payment reconciliation and fraud detection. Reconcile merchant, network and bank "
            "files into reason-coded breaks; score card transactions in real time with "
            "streaming C++ rules plus an ML model."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        log.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - t0) * 1000, 2),
            },
        )
        return response

    def resolve_run(s: Store, run_id: int | None) -> int:
        rid = run_id if run_id is not None else s.latest_run_id()
        if rid is None:
            raise HTTPException(404, "no reconciliation runs yet: POST /reconcile first")
        if s.run_report(rid) is None:
            raise HTTPException(404, f"run {rid} not found")
        return rid

    # ---- dashboard --------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard():
        return FileResponse(DASHBOARD, media_type="text/html")

    # ---- health ---------------------------------------------------------------------

    @app.get("/health", response_model=HealthOut, tags=["ops"])
    def health(request: Request, s: StoreDep) -> HealthOut:
        try:
            db_ok = s.ping()
        except Exception:  # noqa: BLE001 - report, don't crash the health check
            db_ok = False
        scorer = request.app.state.scorer
        model_ok = bool(scorer and scorer.model is not None)
        return HealthOut(
            status="ok" if db_ok and engine_cpp.available() else "degraded",
            version=__version__,
            database=db_ok,
            cpp_engine=engine_cpp.available(),
            fraud_model=model_ok,
            reconcile_engine=request.app.state.recon_engine,
        )

    # ---- fraud scoring ------------------------------------------------------------------

    @app.post("/transactions/score", response_model=ScoreOut, tags=["fraud"])
    def score_transaction(txn: TransactionIn, request: Request, s: StoreDep) -> ScoreOut:
        """Score one authorization in real time. The rule engine keeps per-card state, so
        send transactions in time order. Decision: DECLINE if the combined score crosses
        the model threshold, REVIEW if only the rules object, else APPROVE."""
        scorer = request.app.state.scorer
        if scorer is None:
            raise HTTPException(503, "C++ rule engine not built")
        result = scorer.score(txn.model_dump())
        s.save_scored(
            {
                **txn.model_dump(exclude={"lat", "lon"}),
                "rule_score": result["rule_score"],
                "ml_probability": result["ml_probability"],
                "fraud_score": result["fraud_score"],
                "decision": result["decision"],
                "rules_fired": ",".join(result["rules_fired"]),
                "reasons": "; ".join(result["reasons"]),
            }
        )
        return ScoreOut(txn_id=txn.txn_id, **{k: result[k] for k in ScoreOut.model_fields
                                              if k != "txn_id"})  # fmt: skip

    @app.get("/transactions/scored", response_model=list[ScoredTxnOut], tags=["fraud"])
    def scored_transactions(
        s: StoreDep,
        decision: Annotated[str | None, Query(pattern="^(APPROVE|REVIEW|DECLINE)$")] = None,
        flagged: bool = False,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ):
        """Recently scored transactions, newest first. flagged=true hides APPROVE."""
        return s.scored(decision, limit, flagged_only=flagged)

    @app.get("/transactions/score-histogram", response_model=HistogramOut, tags=["fraud"])
    def score_histogram(
        request: Request, s: StoreDep, bins: Annotated[int, Query(ge=2, le=100)] = 20
    ) -> HistogramOut:
        """Distribution of final fraud scores over the most recent 50,000 scored
        transactions, plus the decision threshold in use."""
        scores = np.asarray(s.scored_scores(), dtype=float)
        counts, edges = np.histogram(scores, bins=bins, range=(0.0, 1.0))
        scorer = request.app.state.scorer
        threshold = scorer.model.threshold if scorer and scorer.model else 0.5
        return HistogramOut(
            edges=edges.round(4).tolist(),
            counts=counts.tolist(),
            threshold=float(threshold),
            total=int(len(scores)),
            decisions=s.decision_counts(),
        )

    # ---- reconciliation -------------------------------------------------------------------

    async def _read_upload(f: UploadFile, name: str, limit_mb: int) -> pd.DataFrame:
        data = await f.read()
        if len(data) > limit_mb * 1024 * 1024:
            raise HTTPException(413, f"{name} is larger than {limit_mb} MB")
        try:
            return read_source_csv(io.BytesIO(data))
        except Exception as e:  # noqa: BLE001 - surface parse errors as 422
            raise HTTPException(422, f"{name}: cannot parse CSV ({e})") from e

    @app.post("/reconcile", response_model=ReconcileOut, tags=["reconciliation"])
    async def reconcile_files(
        request: Request,
        merchant_file: Annotated[UploadFile, File(description="merchant_ledger.csv")],
        network_file: Annotated[UploadFile, File(description="network_log.csv")],
        bank_file: Annotated[UploadFile, File(description="bank_settlement.csv")],
        time_window_s: Annotated[int, Query(ge=0, le=86_400)] = 120,
        amount_tol_bps: Annotated[int, Query(ge=0, le=10_000)] = 2000,
    ) -> ReconcileOut:
        """Upload the three source files; get the reconciliation report. Breaks and daily
        reports are stored and can be read back with GET /breaks and GET /reports/{date}."""
        lim = request.app.state.settings.max_upload_mb
        frames = [
            await _read_upload(merchant_file, "merchant_file", lim),
            await _read_upload(network_file, "network_file", lim),
            await _read_upload(bank_file, "bank_file", lim),
        ]
        try:
            sources = Sources(*frames)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        engine = request.app.state.recon_engine
        cfg = ReconConfig(time_window_s=time_window_s, amount_tol_bps=amount_tol_bps)

        def work():
            t0 = time.perf_counter()
            result = reconcile(sources, cfg, engine=engine)
            elapsed = (time.perf_counter() - t0) * 1000
            report = build_report(sources, result)
            daily = {d["date"]: build_report(sources, result, date=d["date"])
                     for d in report["by_day"]}  # fmt: skip
            run_id = request.app.state.store.save_run(engine, report, daily, result.breaks, elapsed)
            return run_id, elapsed, report

        run_id, elapsed, report = await run_in_threadpool(work)
        log.info("reconciled", extra={"run_id": run_id, "rows": len(sources), "ms": elapsed})
        return ReconcileOut(run_id=run_id, engine=engine, elapsed_ms=elapsed, report=report)

    @app.get("/runs", response_model=list[RunOut], tags=["reconciliation"])
    def runs(s: StoreDep, limit: Annotated[int, Query(ge=1, le=200)] = 20):
        return s.list_runs(limit)

    @app.get("/reports/{date}", response_model=ReportOut, tags=["reconciliation"])
    def report_for_date(date: str, s: StoreDep, run_id: int | None = None):
        """Daily reconciliation report (YYYY-MM-DD, by authorization date), from the latest
        run unless run_id is given. Use date=ALL for the whole run."""
        rid = resolve_run(s, run_id)
        if date.upper() == "ALL":
            return s.run_report(rid)
        if not DATE_RE.match(date):
            raise HTTPException(422, "date must be YYYY-MM-DD or ALL")
        rep = s.daily_report(rid, date)
        if rep is None:
            raise HTTPException(404, f"no transactions on {date} in run {rid}")
        return rep

    @app.get("/breaks", response_model=BreaksPage, tags=["reconciliation"])
    def list_breaks(
        s: StoreDep,
        type: BreakType | None = None,  # noqa: A002 - matches the public API (?type=)
        source: Source | None = None,
        date: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None,
        run_id: int | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> BreaksPage:
        """Breaks of a run (latest by default), filtered by reason code, source and date."""
        rid = resolve_run(s, run_id)
        total, items = s.query_breaks(
            rid, type.value if type else None, source.value if source else None, date,
            limit, offset,
        )  # fmt: skip
        return BreaksPage(run_id=rid, total=total, limit=limit, offset=offset, items=items)

    return app


app = create_app()
