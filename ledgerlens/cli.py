"""Command-line entry point. Subcommands are added in later phases."""

import argparse

from ledgerlens import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ledgerlens", description="Payment reconciliation & fraud detection"
    )
    parser.add_argument("--version", action="version", version=f"ledgerlens {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print(f"ledgerlens {__version__}: no command given (try --help)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
