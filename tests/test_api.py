import io

import pytest
from fastapi.testclient import TestClient

from ledgerlens.api.app import create_app
from ledgerlens.config import Settings
from ledgerlens.recon import engine_cpp
from ledgerlens.simulator import SimConfig, generate

needs_cpp = pytest.mark.skipif(not engine_cpp.available(), reason="C++ module not built")

T0 = 1_793_491_200 + 12 * 3600
TXN = {
    "pan_token": "tok_api_test",
    "merchant_id": "MER000001",
    "mcc": 5411,
    "amount_minor": 2500,
    "currency": "INR",
    "auth_ts": T0,
    "lat": 19.076,
    "lon": 72.8777,
}


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    if not engine_cpp.available():
        return None
    from ledgerlens.fraud.training import run

    d = tmp_path_factory.mktemp("model")
    run(n=30_000, seed=4, model_path=d / "m.joblib", report_dir=d, kaggle_path=None)
    return d / "m.joblib"


def make_client(tmp_path, model_path=None, engine="auto"):
    s = Settings(db_url=f"sqlite:///{tmp_path}/api.db", model_path=str(model_path or "missing"),
                 engine=engine)  # fmt: skip
    return TestClient(create_app(s))


@pytest.fixture
def client(tmp_path, model_path):
    with make_client(tmp_path, model_path) as c:
        yield c


@pytest.fixture(scope="module")
def files():
    r = generate(SimConfig(n=5_000, seed=8))

    def csv(df):
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        return buf.getvalue()

    return r, {
        "merchant_file": ("merchant_ledger.csv", csv(r.merchant), "text/csv"),
        "network_file": ("network_log.csv", csv(r.network), "text/csv"),
        "bank_file": ("bank_settlement.csv", csv(r.bank), "text/csv"),
    }


# ---- ops ------------------------------------------------------------------------


def test_health(client):
    body = client.get("/health").json()
    assert body["database"] is True
    assert body["cpp_engine"] == engine_cpp.available()
    assert body["status"] in ("ok", "degraded")


def test_openapi_lists_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/transactions/score", "/reconcile", "/reports/{date}", "/breaks", "/health"):
        assert p in paths


# ---- scoring ----------------------------------------------------------------------


@needs_cpp
def test_score_clean_then_impossible_travel(client):
    ok = client.post("/transactions/score", json=TXN | {"txn_id": "T1"})
    assert ok.status_code == 200
    assert ok.json()["decision"] == "APPROVE" and ok.json()["txn_id"] == "T1"

    far = client.post("/transactions/score", json=TXN | {"auth_ts": T0 + 1200, "lat": 28.61,
                                                          "lon": 77.21})  # fmt: skip
    body = far.json()
    assert body["decision"] in ("DECLINE", "REVIEW")
    assert "IMPOSSIBLE_TRAVEL" in body["rules_fired"]
    assert body["reasons"][0].startswith("IMPOSSIBLE_TRAVEL")
    assert body["ml_probability"] is not None

    scored = client.get("/transactions/scored").json()
    assert len(scored) == 2 and scored[0]["rules_fired"] == "IMPOSSIBLE_TRAVEL"
    assert len(client.get("/transactions/scored?decision=APPROVE").json()) == 1


@needs_cpp
def test_score_without_model_uses_rules_only(tmp_path):
    with make_client(tmp_path, model_path=None) as c:
        assert c.get("/health").json()["fraud_model"] is False
        for i in range(3):  # velocity: 3 txns in 10 minutes
            body = c.post("/transactions/score", json=TXN | {"auth_ts": T0 + 60 * i}).json()
        assert body["decision"] == "DECLINE"
        assert body["ml_probability"] is None
        assert body["fraud_score"] == body["rule_score"]


@pytest.mark.parametrize(
    "bad",
    [
        {"currency": "inr"},
        {"amount_minor": 0},
        {"mcc": 12345},
        {"lat": 91},
        {"unexpected": 1},
        {"pan_token": None},
    ],
)
def test_score_validation(client, bad):
    assert client.post("/transactions/score", json=TXN | bad).status_code == 422


# ---- reconciliation ------------------------------------------------------------------


def test_reports_before_any_run_404(client):
    assert client.get("/reports/2026-11-01").status_code == 404
    assert client.get("/breaks").status_code == 404


def test_reconcile_upload_and_query(client, files):
    sim, f = files
    r = client.post("/reconcile", files=f)
    assert r.status_code == 200, r.text
    body = r.json()
    labels = sim.labels
    assert body["run_id"] == 1
    assert body["report"]["network_transactions"] == len(sim.network)
    assert body["report"]["total_breaks"] == (labels["break_type"] != "").sum()

    # breaks endpoint + filters + pagination
    page = client.get("/breaks", params={"type": "DUPLICATE", "limit": 10}).json()
    assert page["total"] == (labels["break_type"] == "DUPLICATE").sum()
    assert len(page["items"]) == 10 and {b["break_type"] for b in page["items"]} == {"DUPLICATE"}
    nxt = client.get("/breaks", params={"type": "DUPLICATE", "limit": 10, "offset": 10}).json()
    assert {b["id"] for b in nxt["items"]}.isdisjoint({b["id"] for b in page["items"]})
    bank = client.get("/breaks", params={"source": "bank", "limit": 1000}).json()
    assert all(b["source"] == "bank" for b in bank["items"])
    assert client.get("/breaks", params={"type": "NOT_A_CODE"}).status_code == 422

    # daily reports sum to the whole run
    days = body["report"]["by_day"]
    total = 0
    for d in days:
        rep = client.get(f"/reports/{d['date']}").json()
        assert rep["network_transactions"] == d["network_transactions"]
        total += rep["total_breaks"]
    assert total == body["report"]["total_breaks"]
    on_day = client.get("/breaks", params={"date": days[0]["date"], "limit": 1000}).json()
    assert on_day["total"] == days[0]["breaks"]

    assert client.get("/reports/ALL").json()["total_breaks"] == body["report"]["total_breaks"]
    assert client.get("/reports/2020-01-01").status_code == 404
    assert client.get("/reports/not-a-date").status_code == 422
    assert client.get("/reports/2026-11-01", params={"run_id": 99}).status_code == 404

    runs = client.get("/runs").json()
    assert len(runs) == 1 and runs[0]["id"] == 1


def test_reconcile_rejects_bad_files(client, files):
    _, f = files
    bad = dict(f)
    bad["bank_file"] = ("bank.csv", b"bank_ref,txn_id\nBK1,TX1\n", "text/csv")
    r = client.post("/reconcile", files=bad)
    assert r.status_code == 422 and "missing columns" in r.json()["detail"]
    missing = {k: v for k, v in f.items() if k != "network_file"}
    assert client.post("/reconcile", files=missing).status_code == 422


def test_python_engine_setting(tmp_path, files):
    _, f = files
    with make_client(tmp_path, engine="python") as c:
        assert c.get("/health").json()["reconcile_engine"] == "python"
        assert c.post("/reconcile", files=f).json()["engine"] == "python"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("LEDGERLENS_ENGINE", "PYTHON")
    monkeypatch.setenv("LEDGERLENS_LOG_JSON", "false")
    s = Settings.from_env()
    assert s.engine == "python" and s.log_json is False
    monkeypatch.setenv("LEDGERLENS_ENGINE", "rust")
    with pytest.raises(ValueError):
        Settings.from_env()


# ---- dashboard + demo ------------------------------------------------------------------


def test_dashboard_served(client):
    r = client.get("/dashboard")
    assert r.status_code == 200 and "Ledger Lens" in r.text
    assert client.get("/", follow_redirects=False).status_code in (302, 307)


def test_histogram_empty_and_filled(client):
    h = client.get("/transactions/score-histogram?bins=10").json()
    assert h["total"] == 0 and len(h["edges"]) == 11 and sum(h["counts"]) == 0
    if engine_cpp.available():
        client.post("/transactions/score", json=TXN)
        h = client.get("/transactions/score-histogram?bins=10").json()
        assert h["total"] == 1 and sum(h["counts"]) == 1 and 0 < h["threshold"] < 1
        assert sum(h["decisions"].values()) == 1


@needs_cpp
def test_batch_scoring_matches_single_calls(model_path):
    from ledgerlens.fraud.service import ScoringService

    net = generate(SimConfig(n=3_000, seed=12)).network.sort_values(["auth_ts", "network_ref"])
    batch = ScoringService(model_path).score_batch(net)
    single_svc = ScoringService(model_path)
    cols = ["pan_token", "merchant_id", "mcc", "amount_minor", "currency", "auth_ts", "lat", "lon"]
    for i, row in enumerate(net[cols].head(300).to_dict("records")):
        one = single_svc.score(row)
        assert one["decision"] == batch["decision"].iloc[i]
        assert abs(one["fraud_score"] - batch["fraud_score"].iloc[i]) < 1e-9


@needs_cpp
def test_demo_populates_dashboard_data(tmp_path, model_path):
    from ledgerlens.demo import run_demo

    s = Settings(db_url=f"sqlite:///{tmp_path}/demo.db", model_path=str(model_path))
    out = run_demo(5_000, 3, s)
    assert out["scored"] == 5_000 and out["breaks"] > 0
    with TestClient(create_app(s)) as c:
        assert c.get("/runs").json()[0]["id"] == out["run_id"]
        flagged = c.get("/transactions/scored?flagged=true").json()
        assert flagged and all(r["decision"] != "APPROVE" for r in flagged)


def test_json_logging(capsys):
    import json
    import logging

    from ledgerlens.logging_setup import configure_logging

    configure_logging("INFO", json_format=True)
    logging.getLogger("t").info("hello", extra={"run_id": 7})
    line = capsys.readouterr().err.strip().splitlines()[-1]
    rec = json.loads(line)
    assert rec["msg"] == "hello" and rec["run_id"] == 7 and rec["level"] == "INFO"
