"""Stage 1 — parse Synthea FHIR R4 NDJSON into typed tables, load the
warehouse, and emit a data-quality report.

Run: python ingest.py
Output: warehouse tables (patient/encounter/condition/observation/
        medication_request) + results/dq_report.json

GATE: this stage is not "done" until dq_report.json shows zero orphaned FKs.
main() exits non-zero if that invariant is violated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import config
import schema
from warehouse import get_warehouse


# ---------- helpers ----------

def _ref_id(node: dict | None, key: str = "reference") -> str | None:
    """'Patient/abc' -> 'abc'; 'urn:uuid:abc' -> 'abc'; None-safe."""
    if not node:
        return None
    ref = node.get(key)
    if not ref:
        return None
    if ref.startswith("urn:uuid:"):
        return ref.split("urn:uuid:", 1)[1]
    return ref.rsplit("/", 1)[-1] if "/" in ref else ref


def _first_coding(concept: dict | None) -> dict:
    if not concept:
        return {}
    coding = concept.get("coding") or []
    return coding[0] if coding else {}


def _iter_ndjson(path: Path):
    if not path.exists():
        return
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _to_utc_naive(series: pd.Series) -> pd.Series:
    """Parse mixed-offset ISO timestamps to tz-naive UTC for portable storage."""
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_localize(None)


# ---------- per-resource parsers ----------

def parse_patients(fhir_dir: Path) -> pd.DataFrame:
    rows = []
    for r in _iter_ndjson(fhir_dir / "Patient.ndjson"):
        race = ethnicity = None
        for ext in r.get("extension", []):
            url = ext.get("url", "")
            if url.endswith("us-core-race"):
                race = _us_core_text(ext)
            elif url.endswith("us-core-ethnicity"):
                ethnicity = _us_core_text(ext)
        rows.append({
            "patient_id": r["id"],
            "birth_date": r.get("birthDate"),
            "gender": r.get("gender"),
            "race": race,
            "ethnicity": ethnicity,
            "deceased_datetime": r.get("deceasedDateTime"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce").dt.date
        df["deceased_datetime"] = _to_utc_naive(df["deceased_datetime"])
    return df


def _us_core_text(ext: dict) -> str | None:
    for sub in ext.get("extension", []):
        if sub.get("url") == "text":
            return sub.get("valueString")
        if sub.get("url") == "ombCategory":
            return (sub.get("valueCoding") or {}).get("display")
    return None


def parse_encounters(fhir_dir: Path) -> pd.DataFrame:
    rows = []
    for r in _iter_ndjson(fhir_dir / "Encounter.ndjson"):
        etype = (r.get("type") or [{}])[0]
        reason = _first_coding((r.get("reasonCode") or [{}])[0])
        period = r.get("period") or {}
        rows.append({
            "encounter_id": r["id"],
            "patient_id": _ref_id(r.get("subject")),
            "class_code": (r.get("class") or {}).get("code"),
            "type_text": etype.get("text") or _first_coding(etype).get("display"),
            "period_start": period.get("start"),
            "period_end": period.get("end"),
            "reason_code": reason.get("code"),
            "reason_display": reason.get("display"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["period_start"] = _to_utc_naive(df["period_start"])
        df["period_end"] = _to_utc_naive(df["period_end"])
    return df


def parse_conditions(fhir_dir: Path) -> pd.DataFrame:
    rows = []
    for r in _iter_ndjson(fhir_dir / "Condition.ndjson"):
        coding = _first_coding(r.get("code"))
        rows.append({
            "condition_id": r["id"],
            "patient_id": _ref_id(r.get("subject")),
            "encounter_id": _ref_id(r.get("encounter")),
            "code": coding.get("code"),
            "code_system": coding.get("system"),
            "code_display": coding.get("display"),
            "clinical_status": _first_coding(r.get("clinicalStatus")).get("code"),
            "onset_datetime": r.get("onsetDateTime"),
            "recorded_date": r.get("recordedDate"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["onset_datetime"] = _to_utc_naive(df["onset_datetime"])
        df["recorded_date"] = _to_utc_naive(df["recorded_date"])
    return df


def parse_observations(fhir_dir: Path) -> pd.DataFrame:
    """Flatten Observations; panel components (e.g. BP) become their own rows
    so systolic/diastolic/creatinine/BNP are directly queryable by LOINC."""
    rows = []
    for r in _iter_ndjson(fhir_dir / "Observation.ndjson"):
        base = {
            "patient_id": _ref_id(r.get("subject")),
            "encounter_id": _ref_id(r.get("encounter")),
            "effective_datetime": r.get("effectiveDateTime"),
        }
        vq = r.get("valueQuantity") or {}
        top_coding = _first_coding(r.get("code"))
        rows.append({
            **base,
            "observation_id": r["id"],
            "code": top_coding.get("code"),
            "code_display": top_coding.get("display"),
            "value_num": vq.get("value"),
            "value_unit": vq.get("unit"),
            "value_string": r.get("valueString"),
        })
        for i, comp in enumerate(r.get("component") or []):
            cvq = comp.get("valueQuantity") or {}
            ccoding = _first_coding(comp.get("code"))
            rows.append({
                **base,
                "observation_id": f"{r['id']}#c{i}",
                "code": ccoding.get("code"),
                "code_display": ccoding.get("display"),
                "value_num": cvq.get("value"),
                "value_unit": cvq.get("unit"),
                "value_string": comp.get("valueString"),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["effective_datetime"] = _to_utc_naive(df["effective_datetime"])
        df["value_num"] = pd.to_numeric(df["value_num"], errors="coerce")
    return df


def parse_medication_requests(fhir_dir: Path) -> pd.DataFrame:
    rows = []
    for r in _iter_ndjson(fhir_dir / "MedicationRequest.ndjson"):
        coding = _first_coding(r.get("medicationCodeableConcept"))
        rows.append({
            "medication_request_id": r["id"],
            "patient_id": _ref_id(r.get("subject")),
            "encounter_id": _ref_id(r.get("encounter")),
            "code": coding.get("code"),
            "code_display": coding.get("display"),
            "status": r.get("status"),
            "authored_on": r.get("authoredOn"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["authored_on"] = _to_utc_naive(df["authored_on"])
    return df


PARSERS = {
    "patient": parse_patients,
    "encounter": parse_encounters,
    "condition": parse_conditions,
    "observation": parse_observations,
    "medication_request": parse_medication_requests,
}


# ---------- data quality ----------

def data_quality_report(wh) -> dict:
    report: dict = {"row_counts": {}, "referential_integrity": {},
                    "observation_null_value_pct": None, "duplicate_pks": {}}

    for t in schema.SCHEMA:
        report["row_counts"][t] = int(wh.query(f"SELECT count(*) n FROM {t}")["n"][0])

    # referential integrity: orphaned FKs
    total_orphans = 0
    for table, fks in schema.FOREIGN_KEYS.items():
        for col, ref_table, ref_col in fks:
            orphans = int(wh.query(f"""
                SELECT count(*) n FROM {table} t
                WHERE t.{col} IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM {ref_table} r WHERE r.{ref_col} = t.{col})
            """)["n"][0])
            report["referential_integrity"][f"{table}.{col}->{ref_table}"] = orphans
            total_orphans += orphans
    report["total_orphaned_fks"] = total_orphans

    # % observations with null value (both value_num and value_string null)
    obs_n = report["row_counts"]["observation"]
    if obs_n:
        null_obs = int(wh.query(
            "SELECT count(*) n FROM observation WHERE value_num IS NULL AND value_string IS NULL"
        )["n"][0])
        report["observation_null_value_pct"] = round(100 * null_obs / obs_n, 3)

    # duplicate primary keys per table
    for t, pk in schema.PRIMARY_KEY.items():
        dups = int(wh.query(
            f"SELECT count(*) n FROM (SELECT {pk} FROM {t} GROUP BY {pk} HAVING count(*)>1)"
        )["n"][0])
        report["duplicate_pks"][t] = dups

    return report


# ---------- driver ----------

def main() -> int:
    fhir_dir = config.SYNTHEA_FHIR_DIR
    if not fhir_dir.exists():
        print(f"FHIR dir not found: {fhir_dir}. Run Synthea first (see README).")
        return 2

    with get_warehouse() as wh:
        for table, parser in PARSERS.items():
            df = parser(fhir_dir)
            n = wh.write_table(table, df)
            print(f"loaded {table:<20} {n:>8} rows")

        report = data_quality_report(wh)

    out = config.RESULTS_DIR / "dq_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nDQ report -> {out}")
    print(json.dumps(report, indent=2))

    if report["total_orphaned_fks"] != 0:
        print("\nGATE FAILED: orphaned foreign keys present.", file=sys.stderr)
        return 1
    if any(report["duplicate_pks"].values()):
        print("\nGATE FAILED: duplicate primary keys present.", file=sys.stderr)
        return 1
    print("\nGATE PASSED: zero orphaned FKs, zero duplicate PKs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
