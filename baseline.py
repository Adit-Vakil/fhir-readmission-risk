"""Stage 3 — baseline readmission models with leakage-aware cross-validation.

Models   : L2 logistic regression (imputed + scaled) and XGBoost.
CV       : 5-fold StratifiedGroupKFold GROUPED BY patient_id, so a patient's
           encounters never straddle train/test (encounter-level rows, patient-
           level leakage would otherwise inflate metrics).
Metrics  : AUROC and AUPRC only. Readmission is imbalanced (~15% positive), so
           accuracy is not a valid primary metric and is not reported as one.
Sanity   : if mean AUROC > 0.90 we treat it as a possible leakage signal and
           re-run the Stage-2 leakage check before trusting the number.

Run: python baseline.py  ->  results/baseline_metrics.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config
from cohort import FEATURE_COLUMNS

N_SPLITS = 5
AUROC_LEAKAGE_THRESHOLD = 0.90
RANDOM_STATE = 20260705


def load_cohort() -> pd.DataFrame:
    path = config.DATA_DIR / "cohort.parquet"
    if not path.exists():
        import cohort
        cohort.main()
    return pd.read_parquet(path)


def make_models(pos_rate: float) -> dict:
    spw = (1 - pos_rate) / max(pos_rate, 1e-6)  # scale_pos_weight for imbalance
    logreg = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    xgb = XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=spw, eval_metric="aucpr",
        tree_method="hist", random_state=RANDOM_STATE,
    )  # deliberately untuned per the non-goals: no HP search before baseline
    return {"logistic_regression": logreg, "xgboost": xgb}


def cross_validate(df: pd.DataFrame) -> dict:
    X = df[FEATURE_COLUMNS]
    y = df["readmit_30d"].to_numpy()
    groups = df["patient_id"].to_numpy()
    pos_rate = float(y.mean())
    models = make_models(pos_rate)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name, model in models.items():
        fold_auroc, fold_auprc = [], []
        for tr, te in cv.split(X, y, groups):
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            ytr, yte = y[tr], y[te]
            if len(np.unique(yte)) < 2:      # fold has one class -> skip metric
                continue
            model.fit(Xtr, ytr)
            proba = model.predict_proba(Xte)[:, 1]
            fold_auroc.append(roc_auc_score(yte, proba))
            fold_auprc.append(average_precision_score(yte, proba))
        results[name] = {
            "auroc_per_fold": [round(v, 4) for v in fold_auroc],
            "auprc_per_fold": [round(v, 4) for v in fold_auprc],
            "auroc_mean": round(float(np.mean(fold_auroc)), 4),
            "auroc_std": round(float(np.std(fold_auroc)), 4),
            "auprc_mean": round(float(np.mean(fold_auprc)), 4),
            "auprc_std": round(float(np.std(fold_auprc)), 4),
        }
    return results, pos_rate


def leakage_sanity_recheck() -> dict:
    """Re-run the Stage-2 leakage check; triggered when AUROC looks too good."""
    import cohort
    from warehouse import get_warehouse
    with get_warehouse() as wh:
        tbl = cohort._load(wh)
    idx = cohort.add_label(cohort.build_index(tbl), tbl)
    _, contrib = cohort.build_features(idx, tbl)
    return cohort.leakage_check(idx, contrib)  # raises if it now fails


def main() -> int:
    df = load_cohort()
    results, pos_rate = cross_validate(df)

    best_auroc = max(m["auroc_mean"] for m in results.values())
    sanity = {
        "auroc_leakage_threshold": AUROC_LEAKAGE_THRESHOLD,
        "best_mean_auroc": best_auroc,
        "triggered": best_auroc > AUROC_LEAKAGE_THRESHOLD,
    }
    if sanity["triggered"]:
        print(f"AUROC {best_auroc} > {AUROC_LEAKAGE_THRESHOLD}: re-running leakage check...")
        sanity["recheck"] = leakage_sanity_recheck()

    metrics = {
        "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}) grouped by patient_id",
        "primary_metrics": ["AUROC", "AUPRC"],
        "note": "Accuracy intentionally omitted: ~{:.0%} positive class, imbalanced.".format(pos_rate),
        "positive_rate": round(pos_rate, 4),
        "auprc_no_skill_baseline": round(pos_rate, 4),  # AUPRC of a random classifier = prevalence
        "models": results,
        "leakage_sanity_check": sanity,
    }
    out = config.RESULTS_DIR / "baseline_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"\nmetrics -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
