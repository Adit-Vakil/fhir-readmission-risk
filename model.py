"""Shared scoring model for serving (api.py) and visualization (dashboard.py).

- train_model(): fit the XGBoost pipeline on the whole cohort (for scoring new
  patients in the API).
- scored_cohort(): attach HONEST out-of-fold risk scores to every cohort row
  (patient-grouped CV, so a row's score never comes from a model that trained on
  that patient) — this is what the dashboard displays.

Also writes demo_data/cohort_scored.parquet: a small, committable snapshot so the
deployed Streamlit dashboard works without regenerating Synthea data.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config
from cohort import FEATURE_COLUMNS

RANDOM_STATE = 20260705
DEMO_DIR = config.ROOT / "demo_data"


def _xgb(pos_rate: float) -> Pipeline:
    spw = (1 - pos_rate) / max(pos_rate, 1e-6)
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=spw, eval_metric="aucpr",
            tree_method="hist", random_state=RANDOM_STATE)),
    ])


def load_cohort() -> pd.DataFrame:
    path = config.DATA_DIR / "cohort.parquet"
    if not path.exists():
        import cohort
        cohort.main()
    return pd.read_parquet(path)


def train_model(df: pd.DataFrame | None = None) -> Pipeline:
    df = load_cohort() if df is None else df
    y = df["readmit_30d"].to_numpy()
    model = _xgb(float(y.mean()))
    model.fit(df[FEATURE_COLUMNS], y)
    return model


def scored_cohort(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cohort with out-of-fold `risk_score` (honest, patient-grouped)."""
    df = load_cohort() if df is None else df
    y = df["readmit_30d"].to_numpy()
    groups = df["patient_id"].to_numpy()
    scores = np.full(len(df), np.nan)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for tr, te in cv.split(df[FEATURE_COLUMNS], y, groups):
        m = _xgb(float(y[tr].mean()))
        m.fit(df[FEATURE_COLUMNS].iloc[tr], y[tr])
        scores[te] = m.predict_proba(df[FEATURE_COLUMNS].iloc[te])[:, 1]
    out = df.copy()
    out["risk_score"] = scores
    return out


@lru_cache(maxsize=1)
def cached_model() -> Pipeline:
    return train_model()


def score_features(feat_row: pd.DataFrame) -> float:
    return float(cached_model().predict_proba(feat_row[FEATURE_COLUMNS])[:, 1][0])


def main() -> int:
    scored = scored_cohort()
    out = config.DATA_DIR / "cohort_scored.parquet"
    scored.to_parquet(out, index=False)

    # committable demo snapshot for the deployed dashboard (drop internal cols)
    DEMO_DIR.mkdir(exist_ok=True)
    demo_cols = ["encounter_id", "patient_id", "period_start", "period_end",
                 "index_icd10", "index_dx", "readmit_30d", "risk_score",
                 *FEATURE_COLUMNS]
    scored[demo_cols].to_parquet(DEMO_DIR / "cohort_scored.parquet", index=False)

    print(f"scored cohort -> {out}  (n={len(scored)})")
    print(f"demo snapshot -> {DEMO_DIR / 'cohort_scored.parquet'}")
    print(scored[["risk_score", "readmit_30d"]].describe().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
