"""Runtime settings, read from environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _bool(v: str) -> bool:
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    db_url: str = "sqlite:///data/ledgerlens.db"
    model_path: str = "models/fraud_model.joblib"
    engine: str = "auto"  # reconciliation engine: auto | cpp | python
    log_level: str = "INFO"
    log_json: bool = True
    max_upload_mb: int = 200

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        s = cls(
            db_url=env.get("LEDGERLENS_DB_URL", cls.db_url),
            model_path=env.get("LEDGERLENS_MODEL_PATH", cls.model_path),
            engine=env.get("LEDGERLENS_ENGINE", cls.engine).lower(),
            log_level=env.get("LEDGERLENS_LOG_LEVEL", cls.log_level).upper(),
            log_json=_bool(env.get("LEDGERLENS_LOG_JSON", str(cls.log_json))),
            max_upload_mb=int(env.get("LEDGERLENS_MAX_UPLOAD_MB", cls.max_upload_mb)),
        )
        if s.engine not in {"auto", "cpp", "python"}:
            raise ValueError("LEDGERLENS_ENGINE must be auto, cpp or python")
        return s
