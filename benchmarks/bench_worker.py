"""One benchmark run in a fresh process (so peak memory is per-run). Prints JSON.

usage: python bench_worker.py <python|cpp> <data_dir>
"""

import json
import sys
import time

from ledgerlens.recon import ReconConfig, load_sources, reconcile


def main() -> None:
    engine, data_dir = sys.argv[1], sys.argv[2]
    t0 = time.perf_counter()
    sources = load_sources(data_dir)
    t1 = time.perf_counter()
    result = reconcile(sources, ReconConfig(), engine=engine)
    t2 = time.perf_counter()
    print(
        json.dumps(
            {
                "load_s": t1 - t0,
                "reconcile_s": t2 - t1,
                "core_ms": result.core_ms,
                "network_rows": len(sources.network),
                "breaks": len(result.breaks),
            }
        )
    )


if __name__ == "__main__":
    main()
