#!/usr/bin/env python3
"""
STEP 2: Build only the small/reference core.* tables.

Architecture:
  raw.*   = views over original source Parquets (Step 1)
  core.event_reports     = Parquet-backed VIEW (Step 3)
  core.event_patients    = Parquet-backed VIEW (Step 3)
  core.event_drugs       = Parquet-backed VIEW (Step 3)
  core.event_reactions   = Parquet-backed VIEW (Step 3)

This script builds only physical reference tables:
  core.label
  core.ndc
  core.drugsfda
  core.enforcement
  core.orangebook
  core.shortages
  core.meddra_pt
  core.meddra_llt
  core.meddra_soc
  core.meddra_hierarchy

It intentionally never creates/drops/rebuilds core.event_*.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent.parent
LOCALDEPS = SCRIPT_DIR / ".localdeps"
if LOCALDEPS.exists():
    sys.path.insert(0, str(LOCALDEPS))

try:
    import duckdb
except ImportError as exc:
    raise SystemExit(
        "DuckDB is not installed.\n"
        "Install it with:\n"
        "  python3 -m pip install duckdb"
    ) from exc

DEFAULT_DB = SCRIPT_DIR / "data" / "duckdb" / "openfda.duckdb"
DEFAULT_DATA_ROOT = SCRIPT_DIR / "data" / "parquet"
DEFAULT_TEMP = Path(os.environ.get("TMPDIR", "/tmp")) / "openfda_duckdb"

REFERENCE_TABLES = (
    "label",
    "ndc",
    "drugsfda",
    "enforcement",
    "orangebook",
    "shortages",
)


def log(message: str = "") -> None:
    print(message, file=sys.stderr, flush=True)


def sql_string(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def sql_path(path: Path) -> str:
    return sql_string(path.as_posix())


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def full_name(schema: str, name: str) -> str:
    return f"{qident(schema)}.{qident(name)}"


def relation_type(con, schema: str, name: str) -> str | None:
    row = con.execute(
        """
        SELECT table_type
        FROM information_schema.tables
        WHERE table_schema = ?
          AND table_name = ?
        LIMIT 1
        """,
        [schema, name],
    ).fetchone()
    return None if row is None else str(row[0])


def relation_exists(con, schema: str, name: str) -> bool:
    return relation_type(con, schema, name) is not None


def drop_relation(con, schema: str, name: str) -> None:
    kind = relation_type(con, schema, name)
    if kind is None:
        return

    relation = full_name(schema, name)
    if "VIEW" in kind.upper():
        con.execute(f"DROP VIEW {relation}")
    else:
        con.execute(f"DROP TABLE {relation}")


def duckdb_memory_limit(value: str) -> str:
    text = str(value).strip()
    if not text.endswith("%"):
        return text

    try:
        percentage = float(text[:-1])
    except ValueError as exc:
        raise ValueError(
            "--memory-limit must be e.g. 64GB or 75%"
        ) from exc

    if not 0 < percentage <= 100:
        raise ValueError("memory percentage must be in (0, 100]")

    total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return f"{int(total_bytes * percentage / 100)}B"


def configure(con, threads: int, memory_limit: str, temp_directory: Path, max_temp_size: str) -> None:
    temp_directory.mkdir(parents=True, exist_ok=True)

    con.execute("PRAGMA enable_progress_bar")
    con.execute("SET enable_progress_bar = true")
    con.execute("SET enable_progress_bar_print = true")
    con.execute("SET progress_bar_time = 1000")
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"SET memory_limit = {sql_string(duckdb_memory_limit(memory_limit))}")
    con.execute(f"SET temp_directory = {sql_path(temp_directory)}")
    con.execute(f"SET max_temp_directory_size = {sql_string(max_temp_size)}")
    con.execute("SET preserve_insertion_order = false")


def create_table(con, schema: str, name: str, select_sql: str, rebuild: bool, checkpoint_each: bool) -> None:
    existing = relation_type(con, schema, name)

    if existing is not None:
        if rebuild:
            log(f"DROP   {schema}.{name} ({existing})")
            drop_relation(con, schema, name)
        else:
            log(f"SKIP   {schema}.{name} (already exists: {existing})")
            return

    started = time.time()
    log(f"BUILD  {schema}.{name}")

    con.execute(
        f"CREATE TABLE {full_name(schema, name)} AS\n{select_sql}"
    )

    elapsed = time.time() - started
    timing = f"{elapsed:.1f}s" if elapsed < 60 else f"{elapsed / 60:.1f}m"
    log(f"DONE   {schema}.{name} [{timing}]")

    if checkpoint_each:
        con.execute("CHECKPOINT")


def create_reference_tables(con, rebuild: bool, checkpoint_each: bool) -> None:
    log("\n=== REFERENCE openFDA DATASETS ===")

    for name in REFERENCE_TABLES:
        if not relation_exists(con, "raw", name):
            log(f"MISS   raw.{name}; skipping core.{name}")
            continue

        create_table(
            con,
            "core",
            name,
            f"SELECT * FROM {full_name('raw', name)}",
            rebuild,
            checkpoint_each,
        )


def find_meddra_ascii_root(data_root: Path) -> Path | None:
    direct = data_root / "MedDRA_29_0_English" / "MedAscii"
    if direct.exists():
        return direct

    candidates = sorted(data_root.glob("MedDRA_*_English/MedAscii"))
    return candidates[-1] if candidates else None


def create_meddra_tables(con, data_root: Path, rebuild: bool, checkpoint_each: bool) -> None:
    log("\n=== MEDDRA ===")

    medascii = find_meddra_ascii_root(data_root)
    if medascii is None:
        log("MISS   MedDRA MedAscii directory; skipping MedDRA.")
        return

    files = {
        "meddra_pt": medascii / "pt.asc",
        "meddra_llt": medascii / "llt.asc",
        "meddra_soc": medascii / "soc.asc",
        "meddra_hierarchy": medascii / "mdhier.asc",
    }

    for table_name, path in files.items():
        if not path.exists():
            log(f"MISS   {path}")
            continue

        create_table(
            con,
            "core",
            table_name,
            f"""
            SELECT *
            FROM read_csv(
                {sql_path(path)},
                delim = '$',
                header = false,
                all_varchar = true,
                auto_detect = true,
                ignore_errors = true
            )
            """,
            rebuild,
            checkpoint_each,
        )



def columns(con, schema: str, table: str) -> dict[str, str]:
    rows = con.execute(
        """
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = ?
          AND table_name = ?
        ORDER BY ordinal_position
        """,
        [schema, table],
    ).fetchall()
    return {str(name): str(dtype) for name, dtype in rows}


def json_expr_for_column(column_name: str, dtype: str) -> str:
    c = qident(column_name)
    t = dtype.upper()

    if t == "JSON":
        return f"CAST({c} AS JSON)"

    if "VARCHAR" in t or "CHAR" in t or "STRING" in t:
        return f"TRY_CAST({c} AS JSON)"

    if (
        "STRUCT" in t
        or "LIST" in t
        or "MAP" in t
        or t.endswith("[]")
        or "ARRAY" in t
    ):
        return f"to_json({c})"

    return f"to_json({c})"


def bool_expr(event_cols: dict[str, str], name: str) -> str:
    if name not in event_cols:
        return "FALSE"

    c = qident(name)

    return (
        "CASE WHEN lower(trim(CAST("
        + c
        + " AS VARCHAR))) IN ('1','true','t','yes','y') "
          "THEN TRUE ELSE FALSE END"
    )


def year_expr(event_cols: dict[str, str]) -> str:
    for candidate in (
        "receiptdate",
        "receivedate",
        "transmissiondate",
    ):
        if candidate in event_cols:
            c = qident(candidate)

            return (
                "year(COALESCE("
                f"try_strptime(CAST({c} AS VARCHAR), '%Y%m%d'),"
                f"try_strptime(CAST({c} AS VARCHAR), '%Y-%m-%d'),"
                f"try_cast({c} AS TIMESTAMP)"
                "))"
            )

    return "NULL::INTEGER"


def print_inventory(con) -> None:
    print("\n" + "=" * 80)
    print("DUCKDB INVENTORY")
    print("=" * 80)

    rows = con.execute(
        """
        SELECT table_schema, table_name, table_type
        FROM information_schema.tables
        WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
        ORDER BY table_schema, table_name
        """
    ).fetchall()

    current_schema = None
    for schema, name, table_type in rows:
        if schema != current_schema:
            print(f"\n[{schema}]")
            current_schema = schema
        print(f"  {schema}.{name:<32} {table_type}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="STEP 2: build only reference + MedDRA physical core tables."
    )

    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(32, os.cpu_count() or 1)),
    )
    parser.add_argument("--memory-limit", default="75%")
    parser.add_argument("--temp-directory", type=Path, default=DEFAULT_TEMP)
    parser.add_argument("--max-temp-size", default="1TiB")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild only reference/MedDRA tables. core.event_* is never touched.",
    )
    parser.add_argument("--checkpoint-each", action="store_true")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--skip-meddra", action="store_true")

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    db_path = args.db.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    temp_directory = args.temp_directory.expanduser().resolve()

    if not db_path.exists():
        parser.error(f"DuckDB database does not exist: {db_path}\nRun Step 1 first.")

    if not data_root.exists():
        parser.error(f"Data root does not exist: {data_root}")

    temp_directory.mkdir(parents=True, exist_ok=True)
    db_disk = shutil.disk_usage(db_path.parent)
    temp_disk = shutil.disk_usage(temp_directory)

    log("=" * 80)
    log("STEP 2 - REFERENCE / MEDDRA CORE LAYER")
    log("=" * 80)
    log(f"Database    : {db_path}")
    log(f"Data root   : {data_root}")
    log(f"Threads     : {args.threads}")
    log(f"Memory      : {args.memory_limit}")
    log(f"DuckDB      : {duckdb.__version__}")
    log(f"Temp        : {temp_directory}")
    log(f"Max temp    : {args.max_temp_size}")
    log(f"Temp free   : {temp_disk.free / 1024**3:,.2f} GiB")
    log(f"DB disk free: {db_disk.free / 1024**3:,.2f} GiB")
    log("")
    log("IMPORTANT: core.event_* is owned by Step 3 and is NOT modified here.")


    con = duckdb.connect(str(db_path))

    try:
        configure(
            con,
            threads=args.threads,
            memory_limit=args.memory_limit,
            temp_directory=temp_directory,
            max_temp_size=args.max_temp_size,
        )

        if not relation_exists(con, "raw", "event"):
            raise SystemExit("raw.event does not exist. Run Step 1 first.")

        con.execute("CREATE SCHEMA IF NOT EXISTS core")

        if not args.skip_reference:
            create_reference_tables(
                con,
                rebuild=args.rebuild,
                checkpoint_each=args.checkpoint_each,
            )

        if not args.skip_meddra:
            create_meddra_tables(
                con,
                data_root=data_root,
                rebuild=args.rebuild,
                checkpoint_each=args.checkpoint_each,
            )

        log("\nRunning ANALYZE ...")
        con.execute("ANALYZE")

        if not args.checkpoint_each:
            log("Running final CHECKPOINT ...")
            con.execute("CHECKPOINT")

        print_inventory(con)

    finally:
        con.close()

    print(
        """
Step 2 complete.

This script intentionally did NOT touch:
  core.event_reports
  core.event_patients
  core.event_drugs
  core.event_reactions

Those four are managed by Step 3 as Parquet-backed views.
"""
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

