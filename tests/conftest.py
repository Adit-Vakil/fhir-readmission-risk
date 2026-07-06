"""Shared fixtures. The warehouse is built once per test session; if the
tables are missing (fresh clone), ingest is run to populate them."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import schema  # noqa: E402
from warehouse import get_warehouse  # noqa: E402


@pytest.fixture(scope="session")
def wh():
    w = get_warehouse()
    have = set(w.tables())
    if not set(schema.SCHEMA).issubset(have):
        w.close()
        import ingest
        if ingest.main() != 0:
            pytest.fail("ingest failed / DQ gate not clean; cannot run tests")
        w = get_warehouse()
    yield w
    w.close()


@pytest.fixture(scope="session")
def cohort_df():
    """Built cohort dataframe (Stage 2). Rebuilt if absent."""
    path = config.DATA_DIR / "cohort.parquet"
    if not path.exists():
        import cohort
        cohort.main()
    import pandas as pd
    return pd.read_parquet(path)
