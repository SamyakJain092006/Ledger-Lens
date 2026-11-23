"""Three-way reconciliation of merchant ledger, network log and bank settlement file."""

from ledgerlens.recon.common import ReconConfig, ReconResult, Sources, load_sources

__all__ = ["ReconConfig", "ReconResult", "Sources", "load_sources", "reconcile"]


def reconcile(sources: Sources, cfg: ReconConfig | None = None, engine: str = "python"):
    """Run reconciliation with the chosen engine ('python' or 'cpp')."""
    cfg = cfg or ReconConfig()
    if engine == "python":
        from ledgerlens.recon.engine_py import reconcile_py

        return reconcile_py(sources, cfg)
    if engine == "cpp":
        from ledgerlens.recon.engine_cpp import reconcile_cpp

        return reconcile_cpp(sources, cfg)
    raise ValueError(f"unknown engine: {engine!r}")
