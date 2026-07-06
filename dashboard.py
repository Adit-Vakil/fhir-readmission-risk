"""Stage 5 — Streamlit dashboard: cohort readmission trend + patient drill-down.

Run: streamlit run dashboard.py

Reads the scored cohort from the live warehouse output (data/cohort_scored.parquet)
or, on a fresh deploy, the committed demo snapshot (demo_data/cohort_scored.parquet)
so the deployed app works without regenerating Synthea data. The per-patient
agent abstract runs live when ANTHROPIC_API_KEY and a populated warehouse are
available (locally); otherwise the panel explains how to enable it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from cohort import FEATURE_COLUMNS

ACCENT = "#c1440e"  # risk accent (terracotta), readable on light/dark

st.set_page_config(page_title="CVD Readmission Risk", page_icon="🫀", layout="wide")


@st.cache_data
def load_scored() -> pd.DataFrame:
    for path in (config.DATA_DIR / "cohort_scored.parquet",
                 config.ROOT / "demo_data" / "cohort_scored.parquet"):
        if path.exists():
            df = pd.read_parquet(path)
            df["period_start"] = pd.to_datetime(df["period_start"])
            df["index_year"] = df["period_start"].dt.year
            return df
    return pd.DataFrame()


@st.cache_data
def load_metrics() -> dict:
    p = config.RESULTS_DIR / "baseline_metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


df = load_scored()
st.title("🫀 CVD 30-Day Readmission Risk")
st.caption("Data is **100% synthetic** (Synthea) — for portfolio/demo purposes only. "
           "Not a clinical tool; synthetic data does not reproduce real prevalence.")

if df.empty:
    st.error("No scored cohort found. Run `python model.py` (after ingest + cohort).")
    st.stop()

tab_cohort, tab_patient = st.tabs(["Cohort overview", "Patient drill-down"])

with tab_cohort:
    metrics = load_metrics()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Index admissions", len(df))
    c2.metric("Patients", df["patient_id"].nunique())
    c3.metric("30-day readmit rate", f"{df['readmit_30d'].mean():.1%}")
    if metrics.get("models"):
        best = max(m["auroc_mean"] for m in metrics["models"].values())
        c4.metric("Best CV AUROC", f"{best:.3f}")

    st.subheader("Readmission rate by index-admission year")
    by_year = (df.groupby("index_year")
                 .agg(readmit_rate=("readmit_30d", "mean"), n=("readmit_30d", "size"))
                 .reset_index())
    st.line_chart(by_year, x="index_year", y="readmit_rate", color=ACCENT, height=280)
    st.caption("Rate = fraction of that year's index inpatient CVD admissions with an "
               "inpatient readmission within 30 days.")

    st.subheader("Predicted risk score distribution, by actual outcome")
    dist = df.assign(outcome=df["readmit_30d"].map({0: "Not readmitted", 1: "Readmitted"}))
    hist = (dist.assign(bin=(dist["risk_score"] * 20).round() / 20)
                .groupby(["bin", "outcome"]).size().reset_index(name="count"))
    pivot = hist.pivot(index="bin", columns="outcome", values="count").fillna(0)
    st.bar_chart(pivot, height=280)

with tab_patient:
    left, right = st.columns([1, 2])
    with left:
        pid = st.selectbox("Patient", sorted(df["patient_id"].unique()))
        prow = df[df["patient_id"] == pid].sort_values("period_start").iloc[-1]
        st.metric("30-day readmission risk", f"{prow['risk_score']:.1%}")
        st.write(f"**Index diagnosis:** {prow['index_dx']} "
                 f"(ICD-10 {prow['index_icd10']})")
        st.write(f"**Actual outcome:** "
                 f"{'Readmitted ≤30d' if prow['readmit_30d'] else 'Not readmitted'}")
        feats = pd.DataFrame({"feature": FEATURE_COLUMNS,
                              "value": [prow[c] for c in FEATURE_COLUMNS]})
        st.dataframe(feats, hide_index=True, use_container_width=True)

    with right:
        st.subheader("Agent risk abstract")
        warehouse_ready = Path(config.DUCKDB_PATH).exists()
        key_env = "GEMINI_API_KEY" if config.AGENT_PROVIDER == "google" else "ANTHROPIC_API_KEY"
        if not config.agent_key_present():
            st.info(f"Set `{key_env}` (AGENT_PROVIDER={config.AGENT_PROVIDER}) and run locally "
                    "with a populated warehouse to generate a grounded risk abstract.")
        elif not warehouse_ready:
            st.info("Agent abstract needs the local warehouse (run `python ingest.py`). "
                    "The deployed demo ships risk scores only.")
        elif st.button("Generate grounded abstract", type="primary"):
            with st.spinner("Summarizing this patient's FHIR record..."):
                from agent import summarize_patient
                out = summarize_patient(prow["encounter_id"])
            a = out["abstract"]
            fr = out["faithfulness"]
            (st.success if fr["passed"] else st.warning)(
                f"Faithfulness check: {'PASSED' if fr['passed'] else 'FAILED'} "
                f"({fr['n_factual_claims']} claims, {fr['n_unfaithful']} unfaithful)")
            st.markdown("**Key risk factors**")
            for c in a["key_risk_factors"]:
                st.markdown(f"- {c['statement']}  \n  ↳ evidence: {', '.join(c['evidence_fact_ids'])}")
            if a["contradictory_signals"]:
                st.markdown("**Contradictory / reassuring signals**")
                for c in a["contradictory_signals"]:
                    st.markdown(f"- {c['statement']}  \n  ↳ evidence: {', '.join(c['evidence_fact_ids'])}")
            st.markdown("**Suggested follow-up**")
            for s in a["suggested_followup"]:
                st.markdown(f"- {s}")
            with st.expander("Source facts (what the agent was allowed to use)"):
                for f in out["source_facts"]:
                    st.text(f"[{f['id']}] ({f['kind']}) {f['text']}")
