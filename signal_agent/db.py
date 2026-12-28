#!/usr/bin/env python3
"""Shared read-only DuckDB connection helper for the signal agent."""

from __future__ import annotations

import atexit
import os
import re
import shutil
from pathlib import Path

import duckdb

from . import config

DEFAULT_TEMP_DIRECTORY = Path(os.environ.get("TMPDIR", "/tmp")) / f"signal_agent_duckdb_{os.getpid()}"

_SLURM_MEM_UNIT_TO_MB = {"": 1, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}


def _parse_slurm_mb(value: str | None) -> int | None:
    """SLURM memory value in MB, with an optional K/M/G/T suffix; None if it cannot be parsed."""
    if not value:
        return None
    match = re.fullmatch(r"(\d+)\s*([KMGTkmgt]?)", value.strip())
    if not match:
        return None
    number = int(match.group(1))
    return int(number * _SLURM_MEM_UNIT_TO_MB[match.group(2).upper()])


def _safe_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _slurm_memory_limit_bytes() -> int | None:
    """Memory granted by SLURM, if running under it. DuckDB would otherwise size itself from the
    node's total RAM. A value of 0 (--mem=0, whole node) is treated as no information.
    """

    mem_per_node = _parse_slurm_mb(os.environ.get("SLURM_MEM_PER_NODE"))
    if mem_per_node:
        return mem_per_node * 1024 * 1024

    mem_per_cpu = _parse_slurm_mb(os.environ.get("SLURM_MEM_PER_CPU"))
    cpus = _parse_slurm_mb(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE"))
    if mem_per_cpu and cpus:
        return mem_per_cpu * cpus * 1024 * 1024

    return None


def _default_threads() -> int:
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        parsed = _safe_int(os.environ.get(var))
        if parsed:
            return max(1, parsed)
    return max(1, min(8, os.cpu_count() or 1))


def connect(
    read_only: bool = True,
    threads: int | None = None,
    memory_fraction: float = 1.0,
) -> duckdb.DuckDBPyConnection:
    """threads / memory_fraction let several worker processes share one SLURM
    allocation (run_pipeline.py --workers): each worker gets its own
    connection with threads=cpus//N and memory_fraction=1/N, instead of every
    worker claiming the whole allocation."""
    if not config.DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {config.DB_PATH}\n"
            "Run the 00-03 pipeline scripts at the project root first."
        )

    con = duckdb.connect(str(config.DB_PATH), read_only=read_only)
    con.execute("SET enable_progress_bar = false")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"SET threads = {threads or _default_threads()}")

    limit_bytes = _slurm_memory_limit_bytes()
    if limit_bytes is not None:
        # Leave headroom below the cgroup limit for the Python process
        # itself and other allocations.
        safe_bytes = int(limit_bytes * 0.75 * memory_fraction)
        con.execute(f"SET memory_limit = '{safe_bytes}B'")
    else:
        # No SLURM allocation information: cap DuckDB at 8 GB (shared between workers).
        con.execute(f"SET memory_limit = '{max(1.0, 8.0 * memory_fraction):.2f}GB'")

    DEFAULT_TEMP_DIRECTORY.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{DEFAULT_TEMP_DIRECTORY.as_posix()}'")
    _register_temp_directory_cleanup()

    return con


_cleanup_registered = False


def _register_temp_directory_cleanup() -> None:
    """DEFAULT_TEMP_DIRECTORY is per-PID (signal_agent_duckdb_<pid>) so
    concurrent runs never share spill files, but nothing removed those
    directories afterward -- they accumulate under $TMPDIR across every
    run, and DuckDB spill files for a large query can be sizable. Registered
    once per process; safe to call multiple times (e.g. read_only + write
    connections in the same process)."""
    global _cleanup_registered
    if _cleanup_registered:
        return
    _cleanup_registered = True
    atexit.register(shutil.rmtree, DEFAULT_TEMP_DIRECTORY, ignore_errors=True)


def drop_temp_object(con, name: str) -> None:
    """Drop a connection-local TEMP table or view called `name`, if any.
    The cohort tables (cohort_drug_exposure, cohort_reactions) are TEMP
    TABLEs when Stage 1 builds them from full FAERS, but TEMP VIEWs over the
    cohort database (stage0_preprocessing/cohort_db.py) when Stage 2 attaches
    it -- CREATE OR REPLACE can't switch between the two, so drop first."""
    row = con.execute(
        "SELECT table_type FROM information_schema.tables "
        "WHERE table_catalog = 'temp' AND table_name = ?",
        [name],
    ).fetchone()
    if row is None:
        return
    kind = "VIEW" if row[0] == "VIEW" else "TABLE"
    con.execute(f"DROP {kind} temp.main.{name}")


def sql_literal(value: object) -> str:
    """Quote a string as a DuckDB SQL literal."""
    return "'" + str(value).replace("'", "''") + "'"


def drug_name_predicate(column: str, drug: "config.Drug") -> str:
    """UPPER(column) LIKE pattern1 OR UPPER(column) LIKE pattern2 OR ...
    Patterns are upper-cased here so a lowercase pattern added later still
    matches instead of silently matching nothing."""
    clauses = [
        f"UPPER({column}) LIKE {sql_literal(p.upper())}" for p in drug.name_patterns
    ]
    return "(" + " OR ".join(clauses) + ")"


def cohort_indication_predicate(column: str, cohort: "config.Cohort") -> str:
    """UPPER(TRIM(column)) LIKE pattern1 OR ... Patterns without a literal
    '%' (e.g. the myeloma cohort's exact indication terms) behave as an
    exact match against the trimmed value -- TRIM matters because
    drugindication values with leading/trailing whitespace would otherwise
    fail every exact-match pattern and be silently dropped from cohort
    exposure. Every other cohort-indication site in the pipeline
    (build_cohort_reactions_view, status_breakdown, Cohort.disease_status,
    event_ontology) already trims; this keeps it consistent. A LIKE pattern
    without '%' is still not a true exact match (a bare '_' remains a
    single-character wildcard) -- true today only because no configured
    term contains one."""
    clauses = [
        f"UPPER(TRIM({column})) LIKE {sql_literal(p.upper())}"
        for p in cohort.indication_patterns
    ]
    return "(" + " OR ".join(clauses) + ")"
