"""Central config. Reads .env once; everything else imports from here."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SYNTHEA_FHIR_DIR = DATA_DIR / "synthea" / "fhir"

RESULTS_DIR.mkdir(exist_ok=True)

# --- Warehouse ---
WAREHOUSE_BACKEND = os.getenv("WAREHOUSE_BACKEND", "duckdb").lower()
DUCKDB_PATH = os.getenv("DUCKDB_PATH", str(DATA_DIR / "warehouse.duckdb"))

SNOWFLAKE = {
    "account": os.getenv("SNOWFLAKE_ACCOUNT"),
    "user": os.getenv("SNOWFLAKE_USER"),
    "password": os.getenv("SNOWFLAKE_PASSWORD"),
    "database": os.getenv("SNOWFLAKE_DATABASE", "FHIR_READMIT"),
    "schema": os.getenv("SNOWFLAKE_SCHEMA", "PUBLIC"),
    "warehouse": os.getenv("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
}

# --- Agent ---
# Pluggable LLM provider: "google" (free Gemini, default), "anthropic" (Claude).
AGENT_PROVIDER = os.getenv("AGENT_PROVIDER", "google").lower()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

_DEFAULT_MODEL = {"google": "gemini-2.5-flash", "anthropic": "claude-haiku-4-5"}
AGENT_MODEL = os.getenv("AGENT_MODEL") or _DEFAULT_MODEL.get(AGENT_PROVIDER, "gemini-2.0-flash")


def agent_key_present() -> bool:
    """Whether the selected provider has the credential it needs to run."""
    return {"google": bool(GEMINI_API_KEY),
            "anthropic": bool(ANTHROPIC_API_KEY)}.get(AGENT_PROVIDER, False)

# --- Cohort logic ---
READMISSION_WINDOW_DAYS = 30
PRIOR_ENCOUNTER_LOOKBACK_DAYS = 365
