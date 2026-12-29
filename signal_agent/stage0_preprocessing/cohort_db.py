#!/usr/bin/env python3
"""
Cohort database: a one-time, cohort-only copy of the FAERS event tables.

Every Stage 2 tool only looks at reports inside the cohort (target drug given for a cohort
indication). This module copies, once per cohort, all rows and ALL columns of

    core.event_drugs, core.event_reactions, core.event_reports, core.event_patients

for the cohort's reports into data/duckdb/cohort_<name>.duckdb, plus

    cohort_drug_exposure, cohort_reactions   (same definition as Stage 1)
    faers_totals            total FAERS report count   (drug_class 2x2 background)
    faers_reaction_totals   per-reaction FAERS report count, for every reaction
                            seen in the cohort      (drug_class 2x2 background)
    meta                    cohort name + definition fingerprint

The tools then run the SAME queries against these small tables. Results are
identical because every tool query is already restricted to cohort reports;
the only whole-FAERS quantities (drug_class's background totals) are
precomputed here from full FAERS.

The fingerprint covers the cohort definition in config.py, the Stage 0
reaction exclusions, BUILD_VERSION and the main database file's mtime; a
mismatch rebuilds the file instead of silently using a stale copy.

    python3 -m signal_agent.stage0_preprocessing.cohort_db --cohort MYELOMA
    python3 -m signal_agent.stage0_preprocessing.cohort_db --cohort MYELOMA --rebuild

Stage 1 still uses full FAERS (it needs the whole database as background);
only the cohort-restricted pieces come from here.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

from .. import config, db
from . import event_ontology, faers_dedup

BUILD_VERSION = 2  # Increase to force a rebuild when the file layout changes.
ATTACH_ALIAS = "cohort_db"

# Base tables copied from core.* (restricted to cohort reports) and the temp
# view name each one is exposed under on an attached connection.
EVENT_TABLES = {
    "event_drugs": "cohort_event_drugs",
    "event_reactions": "cohort_event_reactions",
    "event_reports": "cohort_event_reports",
    "event_patients": "cohort_event_patients",
}
# Tables exposed under the same name.
DERIVED_TABLES = (
    "cohort_drug_exposure",
    "cohort_reactions",
    "faers_totals",
    "faers_reaction_totals",
)


def _log(message: str = "") -> None:
    print(message, file=sys.stderr, flush=True)


def cohort_db_path(cohort: config.Cohort) -> Path:
    return config.DB_PATH.parent / f"cohort_{cohort.name.lower()}{config.dedup_suffix()}.duckdb"


def fingerprint(cohort: config.Cohort) -> str:
    parts = [
        f"v{BUILD_VERSION}",
        repr(cohort),
        repr(sorted(event_ontology.excluded_reaction_terms(cohort))),
        f"dedup={config.DEDUPLICATE_REPORTS}",
        (faers_dedup.fingerprint() if config.DEDUPLICATE_REPORTS else ""),
        str(config.DB_PATH.stat().st_mtime_ns),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _stored_fingerprint(path: Path) -> str | None:
    if not path.exists():
        return None
    import duckdb

    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            row = con.execute("SELECT value FROM meta WHERE key = 'fingerprint'").fetchone()
        finally:
            con.close()
    except Exception:
        return None
    return row[0] if row else None


def is_current(cohort: config.Cohort) -> bool:
    return _stored_fingerprint(cohort_db_path(cohort)) == fingerprint(cohort)


def build(cohort: config.Cohort) -> Path:
    """(Re)build the cohort database from full FAERS. One pass over the event
    tables; written to a temp file and renamed, so a killed build never leaves
    a half-written database behind."""
    from ..stage1_signal_detection.disproportionality import (
        cohort_exposure_select_sql,
        cohort_reactions_select_sql,
    )

    path = cohort_db_path(cohort)
    tmp = path.with_name(path.name + ".tmp")
    for p in (tmp, Path(str(tmp) + ".wal")):
        p.unlink(missing_ok=True)

    started = time.time()
    _log(f"Building cohort database for {cohort.name} -> {path}")
    con = db.connect(read_only=True)
    # faers_event_* = core.event_* minus duplicate reports of the same case
    # (or plain core.event_* when config.DEDUPLICATE_REPORTS is False).
    faers_dedup.attach(con)
    con.execute(f"ATTACH '{tmp.as_posix()}' AS out (READ_WRITE)")
    try:
        _log("  cohort_drug_exposure (target drug x cohort indication)...")
        con.execute(f"CREATE TABLE out.cohort_drug_exposure AS {cohort_exposure_select_sql(cohort)}")
        con.execute(
            "CREATE TEMP TABLE _cohort_report_ids AS "
            "SELECT DISTINCT report_id FROM out.cohort_drug_exposure"
        )
        n_reports = con.execute("SELECT COUNT(*) FROM _cohort_report_ids").fetchone()[0]
        _log(f"  {n_reports:,} cohort reports")

        for base in EVENT_TABLES:
            t = time.time()
            con.execute(
                f"""
                CREATE TABLE out.{base} AS
                SELECT * FROM faers_{base}
                WHERE report_id IN (SELECT report_id FROM _cohort_report_ids)
                ORDER BY report_id
                """
            )
            n = con.execute(f"SELECT COUNT(*) FROM out.{base}").fetchone()[0]
            _log(f"  {base}: {n:,} rows ({time.time() - t:.0f}s)")

        con.execute(
            f"CREATE TABLE out.cohort_reactions AS "
            f"{cohort_reactions_select_sql(cohort, source_table='out.event_reactions')}"
        )

        _log("  FAERS-wide background totals (drug_class 2x2)...")
        con.execute(
            "CREATE TABLE out.faers_totals AS "
            "SELECT COUNT(DISTINCT report_id) AS total_reports FROM faers_event_reports"
        )
        con.execute(
            """
            CREATE TABLE out.faers_reaction_totals AS
            SELECT UPPER(TRIM(reactionmeddrapt)) AS reaction,
                   COUNT(DISTINCT report_id) AS n_reports
            FROM faers_event_reactions
            WHERE UPPER(TRIM(reactionmeddrapt)) IN
                  (SELECT DISTINCT UPPER(TRIM(reactionmeddrapt)) FROM out.event_reactions)
            GROUP BY 1
            """
        )

        con.execute("CREATE TABLE out.meta (key VARCHAR, value VARCHAR)")
        con.executemany(
            "INSERT INTO out.meta VALUES (?, ?)",
            [
                ["cohort", cohort.name],
                ["fingerprint", fingerprint(cohort)],
                ["build_version", str(BUILD_VERSION)],
                ["built_at", time.strftime("%Y-%m-%d %H:%M:%S")],
                ["n_cohort_reports", str(n_reports)],
                ["source_db", str(config.DB_PATH)],
            ],
        )
        con.execute("DROP TABLE _cohort_report_ids")
    finally:
        con.execute("DETACH out")
        con.close()

    os.replace(tmp, path)
    _log(f"Cohort database ready: {path} ({time.time() - started:.0f}s)")
    return path


def ensure_built(cohort: config.Cohort, rebuild: bool = False) -> Path:
    if rebuild or not is_current(cohort):
        if not rebuild and cohort_db_path(cohort).exists():
            _log(f"Cohort database {cohort_db_path(cohort)} is out of date (cohort definition or source DB changed); rebuilding.")
        return build(cohort)
    return cohort_db_path(cohort)


def attach(con, cohort: config.Cohort) -> None:
    """Attach the cohort database read-only and expose its tables as TEMP
    VIEWs: cohort_event_drugs/_reactions/_reports/_patients, plus
    cohort_drug_exposure, cohort_reactions, faers_totals, faers_reaction_totals.
    Builds it first if missing or stale."""
    path = ensure_built(cohort)

    attached = {r[0] for r in con.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
    names = list(EVENT_TABLES.values()) + list(DERIVED_TABLES)
    for name in names:
        db.drop_temp_object(con, name)
    if ATTACH_ALIAS in attached:
        con.execute(f"DETACH {ATTACH_ALIAS}")
    con.execute(f"ATTACH '{path.as_posix()}' AS {ATTACH_ALIAS} (READ_ONLY)")

    for base, view in EVENT_TABLES.items():
        con.execute(f"CREATE TEMP VIEW {view} AS SELECT * FROM {ATTACH_ALIAS}.{base}")
    for name in DERIVED_TABLES:
        con.execute(f"CREATE TEMP VIEW {name} AS SELECT * FROM {ATTACH_ALIAS}.{name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", default=None, help="Cohort name (default: config.ACTIVE_COHORT_NAME)")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild even if the existing file is current.")
    args = parser.parse_args()
    cohort = config.get_cohort(args.cohort)
    path = ensure_built(cohort, rebuild=args.rebuild)
    _log(f"{cohort.name}: {path} is current.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
