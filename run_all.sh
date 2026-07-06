#!/usr/bin/env bash
# End-to-end pipeline: (generate) -> ingest -> cohort -> baseline -> model.
# The agent (Stage 4) runs on demand and needs ANTHROPIC_API_KEY.
#
# Usage: ./run_all.sh [N_PATIENTS]   (default 500)
set -euo pipefail
cd "$(dirname "$0")"

PY="./.venv/bin/python"
[ -x "$PY" ] || PY="python3"
N_PATIENTS="${1:-500}"
JAR="tools/synthea-with-dependencies.jar"

echo "== Stage 1a: generate Synthea FHIR (if absent) =="
if [ ! -f "data/synthea/fhir/Patient.ndjson" ]; then
  if command -v java >/dev/null 2>&1 && [ -f "$JAR" ]; then
    mkdir -p data/synthea
    java -jar "$JAR" -p "$N_PATIENTS" -s 20260705 \
      --exporter.baseDirectory ./data/synthea \
      --exporter.fhir.export=true --exporter.fhir.bulk_data=true \
      --exporter.hospital.fhir.export=false \
      --exporter.practitioner.fhir.export=false Massachusetts
  else
    echo "!! Java or $JAR missing. Download the Synthea jar into tools/ and install a JDK." >&2
    echo "   See README (Setup). Skipping generation." >&2
  fi
else
  echo "   data/synthea/fhir already present; skipping generation."
fi

echo "== Stage 1b: ingest -> warehouse + DQ report (GATE: zero orphaned FKs) =="
$PY ingest.py

echo "== Stage 2: cohort + leakage-safe features (GATE: leakage check asserts) =="
$PY cohort.py

echo "== Stage 3: baseline models (AUROC/AUPRC) =="
$PY baseline.py

echo "== Stage 4b: scored cohort + demo snapshot =="
$PY model.py

echo "== Done. Serve: uvicorn api:app  |  Dashboard: streamlit run dashboard.py =="
echo "   Agent abstracts (Stage 4): set ANTHROPIC_API_KEY, then: python agent.py <encounter_id>"
