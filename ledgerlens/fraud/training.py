"""End-to-end training run: data -> model -> metrics report (JSON + Markdown)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance

from ledgerlens.fraud.dataset import KAGGLE_DEFAULT_PATH, Dataset, kaggle_dataset, synthetic_dataset
from ledgerlens.fraud.model import FraudModel, time_split, train
from ledgerlens.simulator import SimConfig, generate

DEFAULT_MODEL_PATH = Path("models/fraud_model.joblib")


def _per_type_recall(model: FraudModel, ds: Dataset) -> dict:
    _, _, te = time_split(ds.order_key)
    s = model.score(ds.X.iloc[te])
    pred = model.decide(s["fraud_score"])
    rule_pred = ds.rule_score[te] >= 0.5
    ft = ds.fraud_type[te]
    out = {}
    for t in sorted(set(ft) - {""}):
        m = ft == t
        out[t] = {
            "n": int(m.sum()),
            "model": float(pred[m].mean()),
            "rules": float(rule_pred[m].mean()),
        }
    return out


def _importance(
    model: FraudModel, ds: Dataset, seed: int, top: int = 10
) -> list[tuple[str, float]]:
    """Permutation importance of the GBM on a test sample (drop in PR-AUC)."""
    _, _, te = time_split(ds.order_key)
    rng = np.random.default_rng(seed)
    idx = rng.choice(te, size=min(len(te), 30_000), replace=False)
    r = permutation_importance(
        model.gbm, ds.X.iloc[idx], ds.y[idx], scoring="average_precision",
        n_repeats=3, random_state=seed, n_jobs=-1,
    )  # fmt: skip
    order = np.argsort(r.importances_mean)[::-1][:top]
    return [(ds.X.columns[i], float(r.importances_mean[i])) for i in order]


def _train_one(ds: Dataset, seed: int) -> tuple[FraudModel, dict]:
    t0 = time.perf_counter()
    model, report = train(ds.X, ds.y, ds.order_key, ds.rule_score, ds.categorical, seed=seed)
    report["train_seconds"] = round(time.perf_counter() - t0, 2)
    report["dataset"] = ds.name
    report["n_features"] = ds.X.shape[1]
    report["importance"] = _importance(model, ds, seed)
    if ds.fraud_type is not None:
        report["recall_by_fraud_type"] = _per_type_recall(model, ds)
    model.meta = report
    return model, report


def run(
    n: int = 300_000,
    seed: int = 42,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    report_dir: str | Path = "benchmarks",
    kaggle_path: str | Path | None = KAGGLE_DEFAULT_PATH,
) -> dict:
    sim_cfg = SimConfig(n=n, seed=seed)
    ds = synthetic_dataset(generate(sim_cfg))
    model, report = _train_one(ds, seed)
    report["sim_config"] = {"n": n, "seed": seed}
    model.save(model_path)
    reports = {"synthetic": report}

    if kaggle_path and Path(kaggle_path).exists():
        kmodel, kreport = _train_one(kaggle_dataset(kaggle_path), seed)
        kmodel.save(Path(model_path).with_name("fraud_model_kaggle.joblib"))
        reports["kaggle"] = kreport
    else:
        reports["kaggle"] = None

    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ml_results.json").write_text(json.dumps(reports, indent=2) + "\n")
    (out / "ml_results.md").write_text(to_markdown(reports, kaggle_path))
    return reports


def _metrics_table(rep: dict) -> list[str]:
    lines = [
        "| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Flagged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rep["test_metrics"].items():
        lines.append(
            f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['accuracy']:.4f} | {m['flagged']:,} |"
        )
    return lines


def to_markdown(reports: dict, kaggle_path) -> str:
    s = reports["synthetic"]
    lines = [
        "# ML fraud model results",
        "",
        "Real metrics from `ledgerlens train` (code: `ledgerlens/fraud/`). All numbers are on "
        "the **test slice**: the last 25% of transactions in time order, never seen during "
        "training, stacking or threshold tuning.",
        "",
        f"## Synthetic data ({s['sim_config']['n']:,} transactions, "
        f"seed {s['sim_config']['seed']})",
        "",
        f"Rows: train {s['rows']['train']:,} / validation {s['rows']['validation']:,} / test "
        f"{s['rows']['test']:,}. Test fraud rate: {100 * s['fraud_rate']['test']:.2f}%. "
        f"Training took {s['train_seconds']} s.",
        "",
        *_metrics_table(s),
        "",
        f"**Why accuracy is misleading:** predicting *legit for everything* scores "
        f"{100 * s['always_legit_accuracy']:.2f}% accuracy while catching zero fraud. With "
        "~1% positives, accuracy is dominated by the easy majority class. PR-AUC (area under "
        "the precision-recall curve) and precision/recall at the operating threshold measure "
        "what matters: how much fraud is caught, and how many good customers are bothered.",
        "",
        "Class imbalance: gradient boosting was trained with and without balanced class "
        f"weights; validation PR-AUC was {s['gbm_val_pr_auc']['None']:.4f} (none) vs "
        f"{s['gbm_val_pr_auc']['balanced']:.4f} (balanced), so `{s['gbm_class_weight']}` "
        "was kept. Thresholds maximise F1 on the validation slice.",
        "",
    ]
    if "recall_by_fraud_type" in s:
        lines += [
            "### Recall by fraud pattern (test slice)",
            "",
            "| Pattern | Test cases | Rules only | Combined model |",
            "|---|---:|---:|---:|",
        ]
        for t, v in s["recall_by_fraud_type"].items():
            lines.append(f"| `{t}` | {v['n']} | {v['rules']:.3f} | {v['model']:.3f} |")
        lines.append("")
    lines += [
        "### Most important features (permutation importance, drop in PR-AUC)",
        "",
        "| Feature | Importance |",
        "|---|---:|",
        *(f"| `{f}` | {v:.4f} |" for f, v in s["importance"]),
        "",
        "## Kaggle credit-card dataset",
        "",
    ]
    k = reports.get("kaggle")
    if k:
        lines += [
            f"Rows: train {k['rows']['train']:,} / validation {k['rows']['validation']:,} / "
            f"test {k['rows']['test']:,}. Test fraud rate: {100 * k['fraud_rate']['test']:.3f}%.",
            "",
            *_metrics_table(k),
            "",
        ]
    else:
        lines += [
            f"Not run: `{kaggle_path}` was not found. Download `creditcard.csv` from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, place it in "
            "`data/raw/`, and re-run `ledgerlens train`.",
            "",
        ]
    lines += [
        "## Caveat",
        "",
        "The synthetic fraud patterns were designed with the same signals the features "
        "measure, so these scores are an upper bound on what to expect from real traffic. "
        "The Kaggle section (when run) is the realistic benchmark.",
    ]
    return "\n".join(lines) + "\n"
