"""Simplified Elixhauser comorbidity mapping from SNOMED Condition codes.

The full Elixhauser index is defined over ICD-9/10. Synthea codes conditions in
SNOMED CT, so we map the chronic-disease SNOMED codes present in the generated
data to their Elixhauser category. `comorbidity_count` (a Stage-2 feature) is
the number of DISTINCT Elixhauser categories a patient has by the index
discharge. This is a documented simplification of the weighted index, sufficient
as a comorbidity-burden feature; it is not a validated van Walraven score.
"""
from __future__ import annotations

# SNOMED code -> Elixhauser category. Extend as new codes appear at scale.
SNOMED_TO_ELIXHAUSER: dict[str, str] = {
    # Congestive heart failure
    "88805009": "congestive_heart_failure",
    # Cardiac arrhythmias
    "49436004": "cardiac_arrhythmias",
    # Valvular disease
    "60573004": "valvular_disease",
    "60234000": "valvular_disease",
    "111287006": "valvular_disease",
    # Pulmonary circulation disorders
    "706870000": "pulmonary_circulation_disorders",
    # Hypertension (uncomplicated)
    "59621000": "hypertension_uncomplicated",
    # Renal failure / CKD
    "431855005": "renal_failure",   # CKD stage 1
    "431856006": "renal_failure",   # CKD stage 2
    "433144002": "renal_failure",   # CKD stage 3
    "431857002": "renal_failure",   # CKD stage 4
    "433146006": "renal_failure",   # CKD stage 5
    "46177005":  "renal_failure",   # ESRD
    "127013003": "renal_failure",   # diabetic kidney disease
    # Diabetes uncomplicated
    "44054006": "diabetes_uncomplicated",
    # Diabetes complicated (end-organ)
    "90781000119102": "diabetes_complicated",   # microalbuminuria d/t T2DM
    "157141000119108": "diabetes_complicated",  # proteinuria d/t T2DM
    # Deficiency anemia
    "271737000": "deficiency_anemia",
    # Obesity
    "162864005": "obesity",
    # Chronic pulmonary disease
    "87433001": "chronic_pulmonary_disease",   # COPD
    "195967001": "chronic_pulmonary_disease",  # asthma
    # Hypothyroidism
    "40930008": "hypothyroidism",
    # Depression (Elixhauser)
    "370143000": "depression",
}


def elixhauser_categories(snomed_codes) -> set[str]:
    return {SNOMED_TO_ELIXHAUSER[c] for c in snomed_codes if c in SNOMED_TO_ELIXHAUSER}
