"""Single source of truth for the warehouse schema.

These are the flattened, typed tables the FHIR NDJSON is parsed into — one
table per FHIR R4 resource type. The SAME DDL is used by both the DuckDB and
Snowflake backends (see warehouse.py), so the schema is swappable, not
rewritten. Types use the portable SQL subset both engines accept.

FHIR resource -> table mapping (see README for the full field-level rationale):
    Patient           -> patient
    Encounter         -> encounter
    Condition         -> condition
    Observation       -> observation
    MedicationRequest -> medication_request
"""
from __future__ import annotations

# table -> ordered [(column, sql_type)]. First column of each fact table that
# ends in _id and is not the table's own pk is a foreign key (see warehouse
# referential-integrity check / DQ report).
SCHEMA: dict[str, list[tuple[str, str]]] = {
    "patient": [
        ("patient_id", "VARCHAR"),      # Patient.id  (pk)
        ("birth_date", "DATE"),          # Patient.birthDate
        ("gender", "VARCHAR"),           # Patient.gender
        ("race", "VARCHAR"),             # US-core race extension
        ("ethnicity", "VARCHAR"),        # US-core ethnicity extension
        ("deceased_datetime", "TIMESTAMP"),  # Patient.deceasedDateTime (nullable)
    ],
    "encounter": [
        ("encounter_id", "VARCHAR"),     # Encounter.id  (pk)
        ("patient_id", "VARCHAR"),       # Encounter.subject -> Patient (FK)
        ("class_code", "VARCHAR"),       # Encounter.class.code  (IMP/AMB/EMER...)
        ("type_text", "VARCHAR"),        # Encounter.type[0].coding[0].display
        ("period_start", "TIMESTAMP"),   # Encounter.period.start
        ("period_end", "TIMESTAMP"),     # Encounter.period.end
        ("reason_code", "VARCHAR"),      # Encounter.reasonCode[0].coding[0].code
        ("reason_display", "VARCHAR"),   # Encounter.reasonCode[0].coding[0].display
    ],
    "condition": [
        ("condition_id", "VARCHAR"),     # Condition.id  (pk)
        ("patient_id", "VARCHAR"),       # Condition.subject -> Patient (FK)
        ("encounter_id", "VARCHAR"),     # Condition.encounter -> Encounter (FK, nullable)
        ("code", "VARCHAR"),             # Condition.code.coding[0].code
        ("code_system", "VARCHAR"),      # Condition.code.coding[0].system
        ("code_display", "VARCHAR"),     # Condition.code.coding[0].display
        ("clinical_status", "VARCHAR"),  # Condition.clinicalStatus
        ("onset_datetime", "TIMESTAMP"), # Condition.onsetDateTime
        ("recorded_date", "TIMESTAMP"),  # Condition.recordedDate
    ],
    "observation": [
        ("observation_id", "VARCHAR"),   # Observation.id  (pk)
        ("patient_id", "VARCHAR"),       # Observation.subject -> Patient (FK)
        ("encounter_id", "VARCHAR"),     # Observation.encounter -> Encounter (FK, nullable)
        ("code", "VARCHAR"),             # Observation.code.coding[0].code (LOINC)
        ("code_display", "VARCHAR"),     # Observation.code.coding[0].display
        ("value_num", "DOUBLE"),         # Observation.valueQuantity.value (nullable)
        ("value_unit", "VARCHAR"),       # Observation.valueQuantity.unit
        ("value_string", "VARCHAR"),     # Observation.valueString / component fallback
        ("effective_datetime", "TIMESTAMP"),  # Observation.effectiveDateTime
    ],
    "medication_request": [
        ("medication_request_id", "VARCHAR"),  # MedicationRequest.id (pk)
        ("patient_id", "VARCHAR"),       # MedicationRequest.subject -> Patient (FK)
        ("encounter_id", "VARCHAR"),     # MedicationRequest.encounter -> Encounter (FK, nullable)
        ("code", "VARCHAR"),             # medicationCodeableConcept.coding[0].code (RxNorm)
        ("code_display", "VARCHAR"),     # medicationCodeableConcept.coding[0].display
        ("status", "VARCHAR"),           # MedicationRequest.status
        ("authored_on", "TIMESTAMP"),    # MedicationRequest.authoredOn
    ],
}

# Primary key per table (used by DQ duplicate check).
PRIMARY_KEY: dict[str, str] = {
    "patient": "patient_id",
    "encounter": "encounter_id",
    "condition": "condition_id",
    "observation": "observation_id",
    "medication_request": "medication_request_id",
}

# Foreign keys: table -> [(column, referenced_table, referenced_column)].
# Drives the referential-integrity portion of the DQ report and test_ingest.
FOREIGN_KEYS: dict[str, list[tuple[str, str, str]]] = {
    "encounter": [("patient_id", "patient", "patient_id")],
    "condition": [
        ("patient_id", "patient", "patient_id"),
        ("encounter_id", "encounter", "encounter_id"),
    ],
    "observation": [
        ("patient_id", "patient", "patient_id"),
        ("encounter_id", "encounter", "encounter_id"),
    ],
    "medication_request": [
        ("patient_id", "patient", "patient_id"),
        ("encounter_id", "encounter", "encounter_id"),
    ],
}


def columns(table: str) -> list[str]:
    return [c for c, _ in SCHEMA[table]]


def ddl(table: str) -> str:
    cols = ",\n    ".join(f"{c} {t}" for c, t in SCHEMA[table])
    return f"CREATE TABLE {table} (\n    {cols}\n)"
