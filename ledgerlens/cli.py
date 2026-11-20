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
