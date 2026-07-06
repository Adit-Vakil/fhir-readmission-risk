"""Stage 5 — FastAPI service: patient_id in -> {risk_score, agent_abstract}.

Run: uvicorn api:app --reload   (or: python api.py)

Risk scores come from the honest out-of-fold scored cohort (model.py). The
agent abstract is generated on demand and requires ANTHROPIC_API_KEY plus a
populated warehouse; when either is missing the endpoint returns the risk score
with abstract=null and a reason, rather than failing.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException

import config
from cohort import FEATURE_COLUMNS

app = FastAPI(title="CVD 30-day Readmission Risk", version="1.0")


@lru_cache(maxsize=1)
def scored() -> pd.DataFrame:
    for path in (config.DATA_DIR / "cohort_scored.parquet",
                 config.ROOT / "demo_data" / "cohort_scored.parquet"):
        if path.exists():
            return pd.read_parquet(path)
    raise RuntimeError("No scored cohort found. Run: python model.py")


def _latest_index_for_patient(patient_id: str) -> pd.Series:
    df = scored()
    rows = df[df["patient_id"] == patient_id]
    if rows.empty:
        raise HTTPException(404, f"patient {patient_id} not in cohort")
    return rows.sort_values("period_start").iloc[-1]


@app.get("/")
def health():
    df = scored()
    return {"status": "ok", "n_index_encounters": int(len(df)),
            "n_patients": int(df["patient_id"].nunique())}


@app.get("/patients")
def patients():
    df = scored()
    latest = df.sort_values("period_start").groupby("patient_id").tail(1)
    return [{"patient_id": r.patient_id, "encounter_id": r.encounter_id,
             "risk_score": round(float(r.risk_score), 4)}
            for r in latest.itertuples()]


def _risk_payload(row: pd.Series) -> dict:
    return {
        "patient_id": row["patient_id"],
        "encounter_id": row["encounter_id"],
        "risk_score": round(float(row["risk_score"]), 4),
        "index_diagnosis": {"icd10": row["index_icd10"], "label": row["index_dx"]},
        "features": {c: (None if pd.isna(row[c]) else round(float(row[c]), 3))
                     for c in FEATURE_COLUMNS},
        "actual_readmit_30d": int(row["readmit_30d"]),
    }


@app.get("/risk/{patient_id}")
def risk(patient_id: str):
    return _risk_payload(_latest_index_for_patient(patient_id))


def _agent_abstract(encounter_id: str) -> dict:
    """Best-effort: needs a populated warehouse + an agent LLM credential."""
    if not config.agent_key_present():
        key = "GEMINI_API_KEY" if config.AGENT_PROVIDER == "google" else "ANTHROPIC_API_KEY"
        return {"abstract": None, "reason": f"{key} not set (AGENT_PROVIDER={config.AGENT_PROVIDER})"}
    try:
        from agent import summarize_patient
        out = summarize_patient(encounter_id)
        return {"abstract": out["abstract"], "faithfulness": out["faithfulness"],
                "source_facts": out["source_facts"]}
    except Exception as e:  # warehouse missing on cloud, etc.
        return {"abstract": None, "reason": f"agent unavailable: {e}"}


@app.get("/patient/{patient_id}")
def patient_summary(patient_id: str):
    """The core endpoint: patient_id in -> {risk_score, agent_abstract}."""
    row = _latest_index_for_patient(patient_id)
    payload = _risk_payload(row)
    payload["agent_abstract"] = _agent_abstract(row["encounter_id"])
    return payload


@app.get("/encounter/{encounter_id}/abstract")
def encounter_abstract(encounter_id: str):
    return _agent_abstract(encounter_id)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
