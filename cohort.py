"""Stage 2 — build the CVD readmission cohort, labels, and leakage-safe features.

Index cohort : inpatient (class IMP) encounters for patients with an established
               circulatory-system diagnosis (ICD-10 I00-I99, via the SNOMED
               crosswalk) whose onset is on/before the index discharge.
Label        : 1 if the patient has ANOTHER inpatient encounter starting within
               READMISSION_WINDOW_DAYS after the index discharge, else 0.

Leakage boundary: the label window opens at the index discharge (period_end).
Every feature is computed using ONLY records timestamped <= period_end, and the
index encounter is excluded from the prior-encounter count. leakage_check()
independently re-inspects each contributing record and ASSERTS that no feature
draws on a timestamp after the window start — it raises (does not just log) on
violation.

Run: python cohort.py  ->  data/cohort.parquet, results/cohort_stats.json,
                            results/leakage_check.json
GATE: leakage_check must pass before Stage 3.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from cardiac_crosswalk import SNOMED_TO_ICD10, index_snomed_codes
from elixhauser import elixhauser_categories
from warehouse import get_warehouse

# LOINC codes for the labs the spec calls out.
OBS_LOINC = {
    "sbp": {"8480-6"},                    # systolic BP (BP-panel component)
    "dbp": {"8462-4"},                    # diastolic BP
    "creatinine": {"2160-0", "38483-4"},  # serum / blood creatinine
    "bnp": {"33762-6", "42637-9", "30934-4"},  # NT-proBNP / BNP
}
WINDOW = pd.Timedelta(days=config.READMISSION_WINDOW_DAYS)
LOOKBACK = pd.Timedelta(days=config.PRIOR_ENCOUNTER_LOOKBACK_DAYS)
MED_ACTIVE_WINDOW = pd.Timedelta(days=90)  # "at discharge" = active in last 90d


def _load(wh):
    return {t: wh.read_table(t) for t in
            ["patient", "encounter", "condition", "observation", "medication_request"]}


def build_index(tbl) -> pd.DataFrame:
    enc, cond = tbl["encounter"], tbl["condition"]
    cvd = cond[cond["code"].isin(index_snomed_codes())][["patient_id", "code", "onset_datetime"]]
    imp = enc[enc["class_code"] == "IMP"].copy()

    rows = []
    cvd_by_pat = {p: g for p, g in cvd.groupby("patient_id")}
    for _, e in imp.iterrows():
        g = cvd_by_pat.get(e["patient_id"])
        if g is None:
            continue
        established = g[g["onset_datetime"] <= e["period_end"]]
        if established.empty:
            continue
        # index ICD-10 = crosswalk of the earliest established CVD dx
        first = established.sort_values("onset_datetime").iloc[0]
        rows.append({
            "encounter_id": e["encounter_id"],
            "patient_id": e["patient_id"],
            "period_start": e["period_start"],
            "period_end": e["period_end"],
            "index_icd10": SNOMED_TO_ICD10[first["code"]][0],
            "index_dx": SNOMED_TO_ICD10[first["code"]][1],
        })
    return pd.DataFrame(rows)


def add_label(index_df, tbl) -> pd.DataFrame:
    enc = tbl["encounter"]
    imp_by_pat = {p: g for p, g in enc[enc["class_code"] == "IMP"].groupby("patient_id")}
    labels, readmit_gaps = [], []
    for _, i in index_df.iterrows():
        g = imp_by_pat.get(i["patient_id"])
        readmit = 0
        gap = np.nan
        if g is not None:
            later = g[(g["encounter_id"] != i["encounter_id"]) &
                      (g["period_start"] > i["period_end"]) &
                      (g["period_start"] <= i["period_end"] + WINDOW)]
            if not later.empty:
                readmit = 1
                gap = (later["period_start"].min() - i["period_end"]).days
        labels.append(readmit)
        readmit_gaps.append(gap)
    out = index_df.copy()
    out["readmit_30d"] = labels
    out["_readmit_gap_days"] = readmit_gaps
    return out


def _last3_mean(df, codes, cutoff):
    """Mean of up to 3 most recent numeric values with effective_datetime<=cutoff.
    Returns (value, max_timestamp_used)."""
    s = df[df["code"].isin(codes) & df["value_num"].notna() &
           (df["effective_datetime"] <= cutoff)]
    if s.empty:
        return np.nan, pd.NaT
    s = s.sort_values("effective_datetime").tail(3)
    return float(s["value_num"].mean()), s["effective_datetime"].max()


def build_features(index_df, tbl):
    enc, cond, obs, med = (tbl["encounter"], tbl["condition"],
                           tbl["observation"], tbl["medication_request"])
    pat = tbl["patient"].set_index("patient_id")
    enc_by = {p: g for p, g in enc.groupby("patient_id")}
    cond_by = {p: g for p, g in cond.groupby("patient_id")}
    obs_by = {p: g for p, g in obs.groupby("patient_id")}
    med_by = {p: g for p, g in med.groupby("patient_id")}

    feats, contrib = [], []  # contrib: per-index max timestamp used, per source
    for _, i in index_df.iterrows():
        pid, start, end, eid = (i["patient_id"], i["period_start"],
                                i["period_end"], i["encounter_id"])
        c_ts = {"period_end_window": end}

        # age at admission, length of stay
        bd = pd.Timestamp(pat.loc[pid, "birth_date"])
        age = (start - bd).days / 365.25
        los = max((end - start).total_seconds() / 86400.0, 0.0)

        # prior encounter count (1yr lookback), index encounter EXCLUDED
        pe = enc_by.get(pid)
        prior = pe[(pe["encounter_id"] != eid) & (pe["period_start"] < start) &
                   (pe["period_start"] >= start - LOOKBACK)] if pe is not None else pe
        prior_n = 0 if prior is None else len(prior)
        if prior is not None and not prior.empty:
            c_ts["prior_encounters"] = prior["period_start"].max()

        # comorbidity count (Elixhauser categories) from dx with onset<=discharge
        pc = cond_by.get(pid)
        if pc is not None:
            established = pc[pc["onset_datetime"] <= end]
            comorb = len(elixhauser_categories(established["code"]))
            if not established.empty:
                c_ts["comorbidity_dx"] = established["onset_datetime"].max()
        else:
            comorb = 0

        # medications active at discharge
        pm = med_by.get(pid)
        if pm is not None:
            active = pm[(pm["authored_on"] <= end) &
                        (pm["authored_on"] >= end - MED_ACTIVE_WINDOW)]
            n_meds = active["code"].nunique()
            if not active.empty:
                c_ts["medications"] = active["authored_on"].max()
        else:
            n_meds = 0

        # last-3 observation means (<= discharge)
        po = obs_by.get(pid, obs.iloc[0:0])
        obsvals = {}
        for key, codes in OBS_LOINC.items():
            val, tsmax = _last3_mean(po, codes, end)
            obsvals[f"{key}_last3_mean"] = val
            if pd.notna(tsmax):
                c_ts[f"obs_{key}"] = max(c_ts.get(f"obs_{key}", tsmax), tsmax)

        feats.append({
            "encounter_id": eid, "patient_id": pid,
            "age_years": round(age, 2),
            "length_of_stay_days": round(los, 3),
            "prior_encounter_count_1yr": prior_n,
            "comorbidity_count": comorb,
            "n_medications_at_discharge": int(n_meds),
            **{k: (round(v, 3) if pd.notna(v) else np.nan) for k, v in obsvals.items()},
        })
        contrib.append({"encounter_id": eid, "period_end": end, "timestamps": c_ts})
    return pd.DataFrame(feats), contrib


FEATURE_COLUMNS = [
    "age_years", "length_of_stay_days", "prior_encounter_count_1yr",
    "comorbidity_count", "n_medications_at_discharge",
    "sbp_last3_mean", "dbp_last3_mean", "creatinine_last3_mean", "bnp_last3_mean",
]


def leakage_check(index_df, contrib) -> dict:
    """Independent assertion: no contributing feature timestamp may exceed the
    label window start (index discharge). Raises AssertionError on any leak."""
    violations = []
    max_over = []
    for row in contrib:
        end = row["period_end"]
        for src, ts in row["timestamps"].items():
            if src == "period_end_window":
                continue
            if pd.notna(ts) and ts > end:
                violations.append({"encounter_id": row["encounter_id"],
                                   "source": src, "timestamp": str(ts),
                                   "window_start": str(end)})
            elif pd.notna(ts):
                max_over.append((end - ts).total_seconds())

    # label integrity: every readmission must start after the window start.
    # A gap of 0 days is valid (a sub-24h readmission floors to 0 days); only a
    # NEGATIVE gap would mean a readmission dated on/before discharge (a leak).
    lab = index_df[index_df["readmit_30d"] == 1]
    bad_gap = int((lab["_readmit_gap_days"] < 0).sum())

    report = {
        "n_index": int(len(index_df)),
        "feature_sources_checked": sorted({s for r in contrib for s in r["timestamps"]
                                           if s != "period_end_window"}),
        "n_timestamp_violations": len(violations),
        "violations_sample": violations[:20],
        "min_margin_seconds_before_window": (min(max_over) if max_over else None),
        "readmissions_at_or_before_window_start": bad_gap,
        "passed": len(violations) == 0 and bad_gap == 0,
    }
    assert report["passed"], (
        f"LEAKAGE CHECK FAILED: {len(violations)} feature timestamps after the "
        f"label window start, {bad_gap} readmissions at/before window start. "
        f"Sample: {violations[:3]}"
    )
    return report


def cohort_stats(df) -> dict:
    n = len(df)
    pos = int(df["readmit_30d"].sum())
    null_rates = {c: round(float(df[c].isna().mean()), 4) for c in FEATURE_COLUMNS}
    return {
        "n_index_encounters": n,
        "n_patients": int(df["patient_id"].nunique()),
        "class_balance": {"readmit_30d=1": pos, "readmit_30d=0": n - pos,
                          "positive_rate": round(pos / n, 4) if n else None},
        "feature_null_rates": null_rates,
        "readmit_gap_days_summary": {
            "median": float(np.nanmedian(df.loc[df.readmit_30d == 1, "_readmit_gap_days"]))
            if pos else None,
        },
    }


def main() -> int:
    with get_warehouse() as wh:
        tbl = _load(wh)

    index_df = build_index(tbl)
    if index_df.empty:
        print("No index encounters found; check cohort definition/data.")
        return 2
    index_df = add_label(index_df, tbl)
    feats, contrib = build_features(index_df, tbl)

    leak = leakage_check(index_df, contrib)  # asserts
    (config.RESULTS_DIR / "leakage_check.json").write_text(json.dumps(leak, indent=2))

    cohort = index_df.merge(feats, on=["encounter_id", "patient_id"])
    out_path = config.DATA_DIR / "cohort.parquet"
    cohort.to_parquet(out_path, index=False)

    stats = cohort_stats(cohort)
    (config.RESULTS_DIR / "cohort_stats.json").write_text(json.dumps(stats, indent=2))

    print(json.dumps(stats, indent=2))
    print(f"\nLEAKAGE CHECK PASSED: {leak['n_index']} index encounters, "
          f"0 timestamp violations across {leak['feature_sources_checked']}.")
    print(f"cohort -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
