"""Command-line entry point: `ledgerlens <command> ...`."""

from __future__ import annotations

import argparse
import time

from ledgerlens import __version__


def _cmd_generate(args: argparse.Namespace) -> int:
    from ledgerlens.simulator import SimConfig, generate, write_outputs

    cfg = SimConfig(
        n=args.n,
        seed=args.seed,
        start=args.start,
        days=args.days,
        refund_rate=args.refund_rate,
        fraud_rate=args.fraud_rate,
        break_rate=args.break_rate,
        id_corrupt_rate=args.id_corrupt_rate,
    )
    t0 = time.perf_counter()
    result = generate(cfg)
    t1 = time.perf_counter()
    paths = write_outputs(result, args.out)
    t2 = time.perf_counter()

    print(f"Generated {cfg.n:,} transactions (seed={cfg.seed}) in {t1 - t0:.2f}s, "
          f"wrote files in {t2 - t1:.2f}s")  # fmt: skip
    for name, path in paths.items():
        print(f"  {name:<13} {path}")
    breaks = result.labels["break_type"].value_counts().drop("", errors="ignore")
    fraud = result.labels["fraud_type"].value_counts().drop("", errors="ignore")
    print("Injected breaks:", ", ".join(f"{k}={v}" for k, v in breaks.items()) or "none")
    print("Injected fraud: ", ", ".join(f"{k}={v}" for k, v in fraud.items()) or "none")
    return 0


def _cmd_reconcile(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from ledgerlens.recon import ReconConfig, load_sources, reconcile
    from ledgerlens.recon.report import build_report, report_markdown

    data = Path(args.data)
    t0 = time.perf_counter()
    sources = load_sources(data)
    t1 = time.perf_counter()
    cfg = ReconConfig(time_window_s=args.time_window, amount_tol_bps=args.amount_tol_bps)
    result = reconcile(sources, cfg, engine=args.engine)
    t2 = time.perf_counter()

    evaluation = None
    truth = data / "truth"
    if (truth / "labels.csv").exists() and not args.no_eval:
        from ledgerlens.recon.evaluate import evaluate
        from ledgerlens.simulator import load_outputs

        gt = load_outputs(data)
        evaluation = evaluate(result, gt.labels, gt.refmap)

    report = build_report(sources, result, date=args.date)
    report["engine"] = args.engine
    report["timing_s"] = {"load": round(t1 - t0, 3), "reconcile": round(t2 - t1, 3)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result.matches.to_csv(out / "matches.csv", index=False)
    result.breaks.to_csv(out / "breaks.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    md = report_markdown(report, evaluation)
    (out / "report.md").write_text(md)

    print(f"Reconciled {len(sources):,} network records with the {args.engine} engine "
          f"in {t2 - t1:.2f}s (load {t1 - t0:.2f}s)")  # fmt: skip
    print(md)
    print(f"Wrote {out}/matches.csv, breaks.csv, report.json, report.md")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from ledgerlens.fraud.training import run

    t0 = time.perf_counter()
    reports = run(n=args.n, seed=args.seed, model_path=args.model, report_dir=args.report_dir,
                  kaggle_path=args.kaggle)  # fmt: skip
    for name, rep in reports.items():
        if rep is None:
            print(f"[{name}] skipped: {args.kaggle} not found (see data/raw/README.md)")
            continue
        print(f"[{name}] test metrics:")
        for model, m in rep["test_metrics"].items():
            print(f"  {model:<34} PR-AUC={m['pr_auc']:.4f} precision={m['precision']:.4f} "
                  f"recall={m['recall']:.4f}")  # fmt: skip
    print(f"Saved {args.model}; report in {args.report_dir}/ml_results.md "
          f"({time.perf_counter() - t0:.1f}s)")  # fmt: skip
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from ledgerlens.config import Settings
    from ledgerlens.demo import run_demo

    settings = Settings.from_env()
    if args.db:
        settings = replace(settings, db_url=args.db)
    out = run_demo(args.n, args.seed, settings)
    print(f"Stored reconciliation run {out['run_id']} ({out['engine']} engine, "
          f"{out['breaks']:,} breaks) and {out['scored']:,} scored transactions "
          f"{out['decisions']} in {settings.db_url}")  # fmt: skip
    print("Start the API with `uv run uvicorn ledgerlens.api.app:app` and open "
          "http://127.0.0.1:8000/dashboard")  # fmt: skip
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ledgerlens", description="Payment reconciliation & fraud detection"
    )
    parser.add_argument("--version", action="version", version=f"ledgerlens {__version__}")
    sub = parser.add_subparsers(dest="command")

    g = sub.add_parser("generate", help="generate synthetic truth set + 3 source files")
    g.add_argument("--n", type=int, default=100_000, help="number of transactions")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", default="data/generated", help="output directory")
    g.add_argument("--start", default="2026-11-01", help="first day (YYYY-MM-DD, UTC)")
    g.add_argument("--days", type=int, default=30)
    g.add_argument("--refund-rate", type=float, default=0.03)
    g.add_argument("--fraud-rate", type=float, default=0.01)
    g.add_argument("--break-rate", type=float, default=0.015, help="rate per break type")
    g.add_argument("--id-corrupt-rate", type=float, default=0.03)
    g.set_defaults(func=_cmd_generate)

    r = sub.add_parser("reconcile", help="3-way reconcile merchant / network / bank files")
    r.add_argument("--data", default="data/generated", help="folder with the 3 source CSVs")
    r.add_argument("--out", default="reports/latest", help="output folder")
    r.add_argument("--engine", choices=["python", "cpp"], default="python")
    r.add_argument("--date", default=None, help="restrict report to one day (YYYY-MM-DD)")
    r.add_argument("--time-window", type=int, default=120, help="fuzzy time window, seconds")
    r.add_argument("--amount-tol-bps", type=int, default=2000, help="fuzzy amount tolerance")
    r.add_argument("--no-eval", action="store_true", help="skip ground-truth evaluation")
    r.set_defaults(func=_cmd_reconcile)

    t = sub.add_parser("train", help="train the ML fraud model and write a metrics report")
    t.add_argument("--n", type=int, default=300_000, help="synthetic transactions to train on")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--model", default="models/fraud_model.joblib")
    t.add_argument("--report-dir", default="benchmarks")
    t.add_argument("--kaggle", default="data/raw/creditcard.csv",
                   help="Kaggle creditcard.csv (used if present)")  # fmt: skip
    t.set_defaults(func=_cmd_train)

    d = sub.add_parser("demo", help="fill the database with a demo run for the dashboard")
    d.add_argument("--n", type=int, default=50_000)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--db", default=None, help="database URL (default: LEDGERLENS_DB_URL)")
    d.set_defaults(func=_cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        print(f"ledgerlens {__version__}: no command given (try --help)")
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
