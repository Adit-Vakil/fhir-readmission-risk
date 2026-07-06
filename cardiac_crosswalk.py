"""SNOMED CT -> ICD-10 crosswalk for the cardiovascular index cohort.

WHY THIS EXISTS: Synthea's FHIR export codes Condition.code in SNOMED CT, not
ICD-10. The cohort spec defines the index population by ICD-10 chapter I
(I00-I99, "Diseases of the circulatory system"). To honor that definition
against SNOMED-coded data we crosswalk each circulatory SNOMED code observed in
the generated data to its ICD-10 equivalent, then select codes that land in
I00-I99.

Mapping decisions (documented, not hand-wavy):
  * Active circulatory disorders map to their I-chapter code.
  * "Old myocardial infarction" (history of MI, SNOMED 399211009) maps to
    I25.2, which IS an I-chapter code, so it is INCLUDED.
  * Post-procedure history/status situations (CABG history, valve-replacement
    history) map to ICD-10 Z-codes (Z95.x) -> EXCLUDED from the I00-I99 index.
  * Abnormal imaging *findings* map to R93.1 -> EXCLUDED.
  * "Injury of heart" is trauma (ICD-10 S26.x) -> EXCLUDED.

This module is the interoperability artifact: it makes the SNOMED<->ICD-10
decision explicit and testable rather than buried in a query string.
"""
from __future__ import annotations

# SNOMED code -> (ICD-10 code, human label). Only circulatory-system SNOMED
# codes observed in the Synthea output are listed; extend as the code set grows.
SNOMED_TO_ICD10: dict[str, tuple[str, str]] = {
    "59621000":         ("I10",     "Essential hypertension"),
    "414545008":        ("I25.9",   "Ischemic heart disease"),
    "401303003":        ("I21.3",   "Acute STEMI"),
    "401314000":        ("I21.4",   "Acute NSTEMI"),
    "22298006":         ("I21.9",   "Myocardial infarction"),
    "399211009":        ("I25.2",   "Old myocardial infarction (history of MI)"),
    "88805009":         ("I50.9",   "Chronic congestive heart failure"),
    "49436004":         ("I48.91",  "Atrial fibrillation"),
    "60573004":         ("I35.0",   "Aortic valve stenosis"),
    "60234000":         ("I35.1",   "Aortic valve regurgitation"),
    "111287006":        ("I36.1",   "Tricuspid valve regurgitation"),
    "706870000":        ("I26.99",  "Acute pulmonary embolism"),
    "230690007":        ("I63.9",   "Cerebrovascular accident (stroke)"),
    "132281000119108":  ("I82.409", "Acute deep venous thrombosis"),
}

# Circulatory SNOMED codes present in the data that DO NOT map into I00-I99 and
# are intentionally excluded from the index cohort (kept here for transparency).
EXCLUDED_NON_I_CHAPTER: dict[str, tuple[str, str]] = {
    "274531002":       ("R93.1", "Abnormal cardiac imaging findings"),
    "399261000":       ("Z95.1", "History of CABG"),
    "1231000119100":   ("Z95.2", "History of aortic valve replacement"),
    "86175003":        ("S26.9", "Injury of heart (trauma)"),
}


def index_snomed_codes() -> set[str]:
    """SNOMED codes whose ICD-10 crosswalk falls in the I00-I99 index range."""
    return set(SNOMED_TO_ICD10.keys())


def icd10_for(snomed_code: str) -> str | None:
    hit = SNOMED_TO_ICD10.get(snomed_code)
    return hit[0] if hit else None
