"""Stage 1 tests: schema validation, join reconciliation, zero orphaned FKs."""
import pytest

import schema


@pytest.mark.parametrize("table", list(schema.SCHEMA))
def test_schema_columns_match(wh, table):
    """Each loaded table has exactly the declared columns, in order."""
    cols = list(wh.query(f"SELECT * FROM {table} LIMIT 0").columns)
    assert cols == schema.columns(table), f"{table} columns drifted from schema"


@pytest.mark.parametrize("table", list(schema.SCHEMA))
def test_tables_non_empty(wh, table):
    n = wh.query(f"SELECT count(*) n FROM {table}")["n"][0]
    assert n > 0, f"{table} is empty"


@pytest.mark.parametrize("table,pk", schema.PRIMARY_KEY.items())
def test_primary_key_not_null_and_unique(wh, table, pk):
    nulls = wh.query(f"SELECT count(*) n FROM {table} WHERE {pk} IS NULL")["n"][0]
    assert nulls == 0, f"{table}.{pk} has nulls"
    dups = wh.query(
        f"SELECT count(*) n FROM (SELECT {pk} FROM {table} GROUP BY {pk} HAVING count(*)>1)"
    )["n"][0]
    assert dups == 0, f"{table}.{pk} has duplicates"


def test_zero_orphaned_foreign_keys(wh):
    for table, fks in schema.FOREIGN_KEYS.items():
        for col, ref_table, ref_col in fks:
            orphans = wh.query(f"""
                SELECT count(*) n FROM {table} t
                WHERE t.{col} IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM {ref_table} r WHERE r.{ref_col} = t.{col})
            """)["n"][0]
            assert orphans == 0, f"{table}.{col}->{ref_table} has {orphans} orphans"


def test_join_row_counts_reconcile(wh):
    """Inner-joining a fact table to its parent must not lose or fan out rows:
    every FK row resolves to exactly one parent (parents have unique PKs)."""
    # condition -> patient (non-null FK): join count == condition count
    base = wh.query("SELECT count(*) n FROM condition WHERE patient_id IS NOT NULL")["n"][0]
    joined = wh.query("""
        SELECT count(*) n FROM condition c
        JOIN patient p ON p.patient_id = c.patient_id
    """)["n"][0]
    assert joined == base, "condition<->patient join changed row count"

    # observation -> encounter (non-null FK)
    base = wh.query("SELECT count(*) n FROM observation WHERE encounter_id IS NOT NULL")["n"][0]
    joined = wh.query("""
        SELECT count(*) n FROM observation o
        JOIN encounter e ON e.encounter_id = o.encounter_id
    """)["n"][0]
    assert joined == base, "observation<->encounter join changed row count"


def test_every_encounter_has_real_patient(wh):
    """Explicit restatement of the Stage-1 gate invariant."""
    orphans = wh.query("""
        SELECT count(*) n FROM encounter e
        WHERE NOT EXISTS (SELECT 1 FROM patient p WHERE p.patient_id = e.patient_id)
    """)["n"][0]
    assert orphans == 0
