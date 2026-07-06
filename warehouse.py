"""Warehouse abstraction: identical schema over DuckDB (default) or Snowflake.

Downstream code (ingest, cohort, api, dashboard) only ever touches the
`Warehouse` interface, so switching backends is an env-var change
(WAREHOUSE_BACKEND=duckdb|snowflake) — never a rewrite. The schema itself
lives in schema.py and is shared verbatim by both implementations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

import config
import schema


class Warehouse(ABC):
    """Minimal typed-table warehouse interface."""

    @abstractmethod
    def write_table(self, name: str, df: pd.DataFrame) -> int:
        """(Re)create `name` from schema.SCHEMA and load df. Returns row count."""

    @abstractmethod
    def read_table(self, name: str) -> pd.DataFrame:
        ...

    @abstractmethod
    def query(self, sql: str) -> pd.DataFrame:
        ...

    @abstractmethod
    def tables(self) -> list[str]:
        ...

    def close(self) -> None:  # optional override
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # shared helper: coerce df to the declared column set/order
    @staticmethod
    def _conform(name: str, df: pd.DataFrame) -> pd.DataFrame:
        cols = schema.columns(name)
        missing = [c for c in cols if c not in df.columns]
        for c in missing:
            df[c] = None
        return df[cols]


class DuckDBWarehouse(Warehouse):
    def __init__(self, path: str = config.DUCKDB_PATH):
        import duckdb

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(path)

    def write_table(self, name: str, df: pd.DataFrame) -> int:
        df = self._conform(name, df)
        self.con.execute(f"DROP TABLE IF EXISTS {name}")
        self.con.execute(schema.ddl(name))
        self.con.register("_incoming", df)
        cols = ", ".join(schema.columns(name))
        self.con.execute(f"INSERT INTO {name} SELECT {cols} FROM _incoming")
        self.con.unregister("_incoming")
        return self.con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]

    def read_table(self, name: str) -> pd.DataFrame:
        return self.con.execute(f"SELECT * FROM {name}").df()

    def query(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def tables(self) -> list[str]:
        return [r[0] for r in self.con.execute("SHOW TABLES").fetchall()]

    def close(self) -> None:
        self.con.close()


class SnowflakeWarehouse(Warehouse):
    """Same schema, same interface, on Snowflake. Only imported if selected."""

    def __init__(self):
        import snowflake.connector as sf

        cfg = config.SNOWFLAKE
        if not cfg["account"]:
            raise RuntimeError(
                "WAREHOUSE_BACKEND=snowflake but SNOWFLAKE_ACCOUNT is unset. "
                "Fill the SNOWFLAKE_* vars in .env or use the duckdb backend."
            )
        self.con = sf.connect(
            account=cfg["account"], user=cfg["user"], password=cfg["password"],
            database=cfg["database"], schema=cfg["schema"], warehouse=cfg["warehouse"],
        )

    def write_table(self, name: str, df: pd.DataFrame) -> int:
        from snowflake.connector.pandas_tools import write_pandas

        df = self._conform(name, df)
        cur = self.con.cursor()
        cur.execute(f"DROP TABLE IF EXISTS {name}")
        cur.execute(schema.ddl(name))
        # write_pandas matches on column name; uppercase to match created DDL
        df = df.rename(columns=str.upper)
        write_pandas(self.con, df, name.upper(), auto_create_table=False)
        cur.execute(f"SELECT count(*) FROM {name}")
        return cur.fetchone()[0]

    def read_table(self, name: str) -> pd.DataFrame:
        return self.query(f"SELECT * FROM {name}")

    def query(self, sql: str) -> pd.DataFrame:
        df = self.con.cursor().execute(sql).fetch_pandas_all()
        df.columns = [c.lower() for c in df.columns]
        return df

    def tables(self) -> list[str]:
        rows = self.con.cursor().execute("SHOW TABLES").fetchall()
        return [r[1].lower() for r in rows]

    def close(self) -> None:
        self.con.close()


def get_warehouse() -> Warehouse:
    backend = config.WAREHOUSE_BACKEND
    if backend == "duckdb":
        return DuckDBWarehouse()
    if backend == "snowflake":
        return SnowflakeWarehouse()
    raise ValueError(f"Unknown WAREHOUSE_BACKEND={backend!r} (use duckdb|snowflake)")
