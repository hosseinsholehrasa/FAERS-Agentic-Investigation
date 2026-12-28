#!/usr/bin/env python3
"""
STEP 1: Create the raw.* DuckDB layer for the local openFDA human-drug data.

Expected project layout:

<repository>/
├── data_pipeline/
│   └── 01_build_raw.py
├── data/
│   ├── duckdb/
│   │   └── openfda.duckdb          # created by this script
│   └── parquet/
│       ├── drugsfda/
│       ├── enforcement/
│       ├── event/
│       ├── label/
│       ├── MedDRA_29_0_English/
│       ├── ndc/
│       ├── orangebook/
│       └── shortages/

This script does ONLY Step 1.

It creates:

    raw.event
    raw.label
    raw.ndc
    raw.drugsfda
    raw.enforcement
    raw.orangebook
    raw.shortages

By default these are DuckDB VIEWS over the original Parquet files:
- all original Parquet columns remain available;
- source Parquet files are not modified;
- the large source dataset is not duplicated into DuckDB.

Default paths are relative to the project root, not to the shell's current directory:

    data root:  <project>/data/parquet
    database:   <project>/data/duckdb/openfda.duckdb

Typical usage from the project root:

    python3 data_pipeline/01_build_raw.py

You can still override paths:

    python3 data_pipeline/01_build_raw.py \
        --data-root /other/openfda/parquet \
        --db /other/path/openfda.duckdb

To physically import all Parquet rows into DuckDB instead of creating views:

    python3 data_pipeline/01_build_raw.py --mode table

For this project, start with the default --mode view.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

try:
    import duckdb
except ImportError as exc:
    raise SystemExit(
        "DuckDB is not installed.\n"
        "Install it with:\n"
        "  python3.12 -m pip install duckdb\n"
        "or activate the project's virtual environment."
    ) from exc


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATA_ROOT = SCRIPT_DIR / "data" / "parquet"
DEFAULT_DB = SCRIPT_DIR / "data" / "duckdb" / "openfda.duckdb"
DEFAULT_TEMP = Path(os.environ.get("TMPDIR", "/tmp")) / "openfda_duckdb"


# Canonical DuckDB relation name -> acceptable folder names.
DATASETS = {
    "event": ("event",),
    "label": ("label",),
    "ndc": ("ndc",),
    "drugsfda": ("drugsfda", "drugfda"),
    "enforcement": ("enforcement",),
    "orangebook": ("orangebook",),
    "shortages": ("shortages", "shortage"),
}


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def sql_string(value: object) -> str:
    """Safely quote a string as a DuckDB SQL literal."""
    return "'" + str(value).replace("'", "''") + "'"


def sql_path(path: Path) -> str:
    return sql_string(path.as_posix())


def qident(name: str) -> str:
    """Quote a SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def parquet_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob("*.parquet"))


def find_dataset_directories(root: Path) -> dict[str, Path]:
    """Locate all available Parquet datasets under data/parquet."""
    found: dict[str, Path] = {}

    for canonical_name, candidate_names in DATASETS.items():
        for candidate in candidate_names:
            directory = root / candidate
            if parquet_files(directory):
                found[canonical_name] = directory.resolve()
                break

    return found


def relation_type(
    con: duckdb.DuckDBPyConnection,
    schema: str,
    name: str,
) -> str | None:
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


def drop_existing_relation(
    con: duckdb.DuckDBPyConnection,
    schema: str,
    name: str,
) -> None:
    kind = relation_type(con, schema, name)

    if kind is None:
        return

    full_name = f"{qident(schema)}.{qident(name)}"

    if "VIEW" in kind.upper():
        con.execute(f"DROP VIEW {full_name}")
    else:
        con.execute(f"DROP TABLE {full_name}")



def duckdb_memory_limit(value: str) -> str:
    """Turn a user-friendly RAM percentage into the byte value DuckDB needs."""
    text = str(value).strip()
    if not text.endswith("%"):
        return text
    try:
        percentage = float(text[:-1])
    except ValueError as error:
        raise ValueError("--memory-limit must be a byte value (e.g. 150GB) or percentage (e.g. 75%)") from error
    if not 0 < percentage <= 100:
        raise ValueError("--memory-limit percentage must be greater than 0 and at most 100")
    total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return "{}B".format(int(total_bytes * percentage / 100))

def configure_duckdb(
    con: duckdb.DuckDBPyConnection,
    threads: int,
    memory_limit: str,
    temp_directory: Path,
) -> None:
    """Set basic DuckDB resource limits."""
    temp_directory.mkdir(parents=True, exist_ok=True)

    con.execute("PRAGMA disable_progress_bar")
    con.execute("SET enable_progress_bar = false")
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"SET memory_limit = {sql_string(duckdb_memory_limit(memory_limit))}")
    con.execute(f"SET temp_directory = {sql_path(temp_directory)}")
    con.execute("SET preserve_insertion_order = false")


def create_raw_view(
    con: duckdb.DuckDBPyConnection,
    name: str,
    directory: Path,
) -> None:
    """Create raw.<name> as a view over all Parquet shards."""
    full_name = f'{qident("raw")}.{qident(name)}'
    parquet_glob = (directory / "*.parquet").resolve()

    kind = relation_type(con, "raw", name)

    if kind is not None and "VIEW" not in kind.upper():
        raise RuntimeError(
            f"{full_name} already exists as a physical table. "
            "Use --rebuild if you want to replace it with a view."
        )

    con.execute(
        f"""
        CREATE OR REPLACE VIEW {full_name} AS
        SELECT *
        FROM read_parquet(
            {sql_path(parquet_glob)},
            union_by_name = true
        )
        """
    )


def create_raw_table(
    con: duckdb.DuckDBPyConnection,
    name: str,
    directory: Path,
) -> None:
    """Physically import all Parquet rows into raw.<name>."""
    full_name = f'{qident("raw")}.{qident(name)}'
    parquet_glob = (directory / "*.parquet").resolve()

    con.execute(
        f"""
        CREATE TABLE {full_name} AS
        SELECT *
        FROM read_parquet(
            {sql_path(parquet_glob)},
            union_by_name = true
        )
        """
    )


def print_raw_objects(con: duckdb.DuckDBPyConnection) -> None:
    rows = con.execute(
        """
        SELECT table_name, table_type
        FROM information_schema.tables
        WHERE table_schema = 'raw'
        ORDER BY table_name
        """
    ).fetchall()

    print("\nCreated raw layer:")
    for name, kind in rows:
        print(f"  raw.{name:<15} {kind}")


def print_schema_preview(
    con: duckdb.DuckDBPyConnection,
    dataset_names: list[str],
) -> None:
    print("\nColumn counts:")
    for name in dataset_names:
        count = con.execute(
            """
            SELECT count(*)
            FROM information_schema.columns
            WHERE table_schema = 'raw'
              AND table_name = ?
            """,
            [name],
        ).fetchone()[0]

        print(f"  raw.{name:<15} {count:,} columns")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="STEP 1: Create raw.* DuckDB objects for openFDA Parquet datasets."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=(
            "Directory containing event/, label/, ndc/, etc. "
            f"(default: {DEFAULT_DATA_ROOT})"
        ),
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"DuckDB database file (default: {DEFAULT_DB})",
    )

    parser.add_argument(
        "--mode",
        choices=("view", "table"),
        default="view",
        help=(
            "view: raw.* points to the original Parquet without copying it; "
            "table: physically import all Parquet rows into DuckDB. "
            "Default: view."
        ),
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(32, os.cpu_count() or 1)),
        help="DuckDB threads (default: min(32, logical CPUs)).",
    )

    parser.add_argument(
        "--memory-limit",
        default="75%",
        help="DuckDB memory limit, e.g. 75%% or 150GB (default: 75%%).",
    )

    parser.add_argument(
        "--temp-directory",
        type=Path,
        default=DEFAULT_TEMP,
        help=f"DuckDB temporary/spill directory (default: {DEFAULT_TEMP}).",
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop and recreate existing raw.* objects.",
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    root = args.data_root.expanduser().resolve()
    db_path = args.db.expanduser().resolve()
    temp_directory = args.temp_directory.expanduser().resolve()

    if not root.exists():
        parser.error(
            f"Parquet data root does not exist:\n  {root}\n\n"
            "Expected project layout:\n"
            "  <repository>/data/parquet/event/\n"
            "  <repository>/data/parquet/label/\n"
            "  <repository>/data/parquet/ndc/\n"
            "  ..."
        )

    datasets = find_dataset_directories(root)

    if not datasets:
        parser.error(
            f"No Parquet datasets were found under:\n  {root}\n\n"
            "Expected folders such as event/, label/, ndc/, drugsfda/, etc."
        )

    if "event" not in datasets:
        log("WARNING: event/ Parquet files were not found.")

    # data/duckdb/ will be created automatically if necessary.
    db_path.parent.mkdir(parents=True, exist_ok=True)

    log("STEP 1 - openFDA raw DuckDB layer")
    log(f"Project   : {SCRIPT_DIR}")
    log(f"Parquet   : {root}")
    log(f"Database  : {db_path}")
    log(f"Mode      : {args.mode}")
    log(f"Threads   : {args.threads}")
    log(f"Memory    : {args.memory_limit}")
    log(f"Temp dir  : {temp_directory}")
    log("")

    total_source_bytes = 0

    for canonical_name in DATASETS:
        directory = datasets.get(canonical_name)

        if directory is None:
            log(f"NOT FOUND  {canonical_name}")
            continue

        files = parquet_files(directory)
        total_bytes = sum(file.stat().st_size for file in files)
        total_source_bytes += total_bytes
        gib = total_bytes / (1024 ** 3)

        log(
            f"FOUND      {canonical_name:<12} "
            f"{len(files):>5,} files   {gib:>9.2f} GiB"
        )

    log(
        f"\nTotal detected Parquet size: "
        f"{total_source_bytes / (1024 ** 3):,.2f} GiB"
    )

    con = duckdb.connect(str(db_path))

    try:
        configure_duckdb(
            con,
            threads=args.threads,
            memory_limit=args.memory_limit,
            temp_directory=temp_directory,
        )

        con.execute("CREATE SCHEMA IF NOT EXISTS raw")

        log("\nBuilding raw.* ...")

        for name, directory in datasets.items():
            full_name = f"raw.{name}"
            existing = relation_type(con, "raw", name)

            if existing is not None:
                if args.rebuild:
                    log(f"DROP       {full_name} ({existing})")
                    drop_existing_relation(con, "raw", name)
                elif args.mode == "table":
                    log(f"SKIP       {full_name} already exists ({existing})")
                    continue

            started = time.time()

            if args.mode == "view":
                create_raw_view(con, name, directory)

                log(
                    f"VIEW       {full_name:<22} "
                    f"[{time.time() - started:.2f}s]"
                )

            else:
                create_raw_table(con, name, directory)

                rows = con.execute(
                    f'SELECT count(*) FROM {qident("raw")}.{qident(name)}'
                ).fetchone()[0]

                log(
                    f"TABLE      {full_name:<22} "
                    f"{rows:,} rows "
                    f"[{time.time() - started:.1f}s]"
                )

        print_raw_objects(con)
        print_schema_preview(con, sorted(datasets))

    finally:
        con.close()

    print(
        "\nStep 1 complete.\n\n"
        f"DuckDB database:\n  {db_path}\n\n"
        "Open it with:\n\n"
        f"  duckdb {db_path}\n\n"
        "Then try:\n\n"
        "  SHOW TABLES FROM raw;\n"
        "  DESCRIBE raw.event;\n"
        "  SELECT * FROM raw.event LIMIT 5;\n"
        "  DESCRIBE raw.label;\n"
        "  DESCRIBE raw.ndc;\n\n"
        "The raw.* layer now exposes all original Parquet columns.\n"
        "It does not yet create optimized analytical tables; that will be Step 2.\n"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



# STEP 1 — create raw.* views over the original Parquet files
# python3 data_pipeline/01_build_raw.py