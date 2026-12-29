#!/usr/bin/env python3
"""
FAERS report de-duplication (Stage 0), explicit identifiers only.

FAERS often holds several reports of ONE clinical case -- e.g. each
manufacturer of each drug on the case files its own report, each with its
own safetyreportid. Counting reports instead of cases inflates every
disproportionality statistic. This module links reports that share an
explicit case identifier and keeps one representative per case, for ALL of
FAERS, so Stage 1's a, b, c and d all come from the same de-duplicated case
universe.

Identifiers of a report: its companynumb plus every duplicatenumb in its
reportduplicate list (other manufacturers' / regulators' numbers for the
same case), upper-cased with whitespace collapsed. An identifier is used to
link reports only when it is unambiguous:
  - at least MIN_ID_LENGTH characters,
  - shared by 2..MAX_REPORTS_PER_ID reports (a number reused across many
    reports is not a case identifier),
  - all of its reports agree on sex and their ages (in years) differ by at
    most MAX_AGE_SPREAD_YEARS (missing values do not conflict).
Reports connected through such identifiers form a candidate case. Because
chains of identifiers can join unrelated reports (A~B via one number, B~C
via another), the WHOLE group must also be consistent: every report agrees
on sex, ages within MAX_AGE_SPREAD_YEARS, and at most MAX_CASE_SIZE reports.
A group that fails is not merged -- its reports stay separate cases
(recorded in faers_case_map with duplicate_method REJECTED_*). The
representative is the latest submission: newest receivedate, then highest
safetyreportversion, then highest report_id. No fuzzy / probabilistic
matching is done.

Output: data/duckdb/faers_dedup.duckdb
    faers_case_map    report_id, case_id, representative_report_id,
                      duplicate_method, cluster_size -- linked reports only;
                      every report not listed is its own case
    excluded_reports  report_id of every non-representative report
    meta              fingerprint and summary counts

attach(con) exposes TEMP VIEWs faers_event_drugs / _reactions / _reports /
_patients: core.event_* without the excluded reports (or unfiltered when
config.DEDUPLICATE_REPORTS is False). Stage 1 and the cohort database read
these views instead of core.event_*.

    python3 -m signal_agent.stage0_preprocessing.faers_dedup [--rebuild]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

from .. import config, db

BUILD_VERSION = 2  # v2: whole-group consistency / size check
MIN_ID_LENGTH = 6
MAX_REPORTS_PER_ID = 50
MAX_AGE_SPREAD_YEARS = 1.0
MAX_CASE_SIZE = 50
ATTACH_ALIAS = "faers_dedup"
EVENT_TABLES = ("event_drugs", "event_reactions", "event_reports", "event_patients")

_AGE_UNIT_TO_YEARS = {"800": 10.0, "801": 1.0, "802": 1 / 12, "803": 1 / 52.1775, "804": 1 / 365.25, "805": 1 / 8766.0}


def _log(message: str = "") -> None:
    print(message, file=sys.stderr, flush=True)


def dedup_db_path() -> Path:
    return config.DB_PATH.parent / "faers_dedup.duckdb"


def fingerprint() -> str:
    parts = [
        f"v{BUILD_VERSION}",
        f"{MIN_ID_LENGTH}/{MAX_REPORTS_PER_ID}/{MAX_AGE_SPREAD_YEARS}/{MAX_CASE_SIZE}",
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


def is_current() -> bool:
    return _stored_fingerprint(dedup_db_path()) == fingerprint()


def build() -> Path:
    path = dedup_db_path()
    tmp = path.with_name(path.name + ".tmp")
    for p in (tmp, Path(str(tmp) + ".wal")):
        p.unlink(missing_ok=True)

    started = time.time()
    _log(f"Building FAERS de-duplication map -> {path}")
    con = db.connect(read_only=True)
    con.execute(f"ATTACH '{tmp.as_posix()}' AS out (READ_WRITE)")
    norm = "regexp_replace(UPPER(TRIM({x})), '\\s+', ' ', 'g')"
    age_years = "CASE " + " ".join(
        f"WHEN patient_onset_age_unit = '{c}' THEN TRY_CAST(patient_onset_age AS DOUBLE) * {f!r}"
        for c, f in _AGE_UNIT_TO_YEARS.items()
    ) + " END"
    try:
        _log("  identifiers (companynumb + reportduplicate list)...")
        con.execute(
            f"""
            CREATE TEMP TABLE ids AS
            SELECT DISTINCT report_id, ident FROM (
                SELECT report_id, {norm.format(x='companynumb')} AS ident
                FROM core.event_reports WHERE companynumb IS NOT NULL
                UNION ALL
                SELECT report_id, {norm.format(x='d.duplicatenumb')} AS ident
                FROM (SELECT report_id, UNNEST(reportduplicate) AS d
                      FROM core.event_reports WHERE reportduplicate IS NOT NULL)
                WHERE d.duplicatenumb IS NOT NULL
            )
            WHERE length(ident) >= {MIN_ID_LENGTH}
            """
        )
        _log("  demographics per report...")
        con.execute(
            f"""
            CREATE TEMP TABLE demo AS
            SELECT report_id,
                   max(patient_sex) FILTER (WHERE patient_sex IN ('1', '2')) AS sex,
                   max({age_years}) AS age
            FROM core.event_patients
            WHERE report_id IN (SELECT report_id FROM ids)
            GROUP BY 1
            """
        )
        _log("  unambiguous identifiers...")
        con.execute(
            f"""
            CREATE TEMP TABLE edges AS
            WITH stats AS (
                SELECT i.ident,
                       COUNT(DISTINCT i.report_id) AS n,
                       COUNT(DISTINCT d.sex) AS n_sex,
                       max(d.age) - min(d.age) AS age_spread
                FROM ids i LEFT JOIN demo d USING (report_id)
                GROUP BY 1
            )
            SELECT i.report_id, i.ident
            FROM ids i JOIN stats s USING (ident)
            WHERE s.n BETWEEN 2 AND {MAX_REPORTS_PER_ID}
              AND s.n_sex <= 1
              AND COALESCE(s.age_spread, 0) <= {MAX_AGE_SPREAD_YEARS}
            """
        )
        n_edges = con.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        _log(f"  {n_edges:,} report-identifier links")

        # Connected components by label propagation: each report's label is
        # the smallest report_id reachable through shared identifiers.
        con.execute("CREATE TEMP TABLE labels AS SELECT DISTINCT report_id, report_id AS lab FROM edges")
        for it in range(1, 100):
            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE new_labels AS
                WITH ident_min AS (
                    SELECT e.ident, min(l.lab) AS lab FROM edges e JOIN labels l USING (report_id) GROUP BY 1
                )
                SELECT e.report_id, least(min(im.lab), any_value(l.lab)) AS lab
                FROM edges e JOIN ident_min im USING (ident) JOIN labels l USING (report_id)
                GROUP BY 1
                """
            )
            changed = con.execute(
                "SELECT COUNT(*) FROM new_labels n JOIN labels l USING (report_id) WHERE n.lab <> l.lab"
            ).fetchone()[0]
            con.execute("CREATE OR REPLACE TEMP TABLE labels AS SELECT * FROM new_labels")
            _log(f"  propagation pass {it}: {changed:,} labels changed")
            if changed == 0:
                break

        _log("  representatives and case map...")
        con.execute(
            f"""
            CREATE TABLE out.faers_case_map AS
            WITH info AS (
                SELECT report_id, max(receivedate) AS receivedate,
                       max(TRY_CAST(safetyreportversion AS INTEGER)) AS version
                FROM core.event_reports
                WHERE report_id IN (SELECT report_id FROM labels)
                GROUP BY 1
            ),
            grp AS (
                SELECT l.lab,
                       COUNT(*) AS n,
                       COUNT(DISTINCT d.sex) AS n_sex,
                       max(d.age) - min(d.age) AS age_spread
                FROM labels l LEFT JOIN demo d USING (report_id)
                GROUP BY 1
            ),
            ranked AS (
                SELECT l.report_id, l.lab AS case_id,
                       CASE
                           WHEN g.n > {MAX_CASE_SIZE} THEN 'REJECTED_too_large'
                           WHEN g.n_sex > 1 OR COALESCE(g.age_spread, 0) > {MAX_AGE_SPREAD_YEARS}
                               THEN 'REJECTED_inconsistent_group'
                           ELSE 'A_explicit_identifier'
                       END AS duplicate_method,
                       first_value(l.report_id) OVER (
                           PARTITION BY l.lab
                           ORDER BY i.receivedate DESC NULLS LAST, i.version DESC NULLS LAST, l.report_id DESC
                       ) AS representative_report_id,
                       COUNT(*) OVER (PARTITION BY l.lab) AS cluster_size
                FROM labels l LEFT JOIN info i USING (report_id) JOIN grp g ON g.lab = l.lab
            )
            SELECT report_id, case_id,
                   -- rejected groups are not merged: each report represents itself
                   CASE WHEN duplicate_method = 'A_explicit_identifier'
                        THEN representative_report_id ELSE report_id END AS representative_report_id,
                   duplicate_method, cluster_size
            FROM ranked
            WHERE cluster_size > 1
            ORDER BY case_id, report_id
            """
        )
        con.execute(
            "CREATE TABLE out.excluded_reports AS SELECT report_id FROM out.faers_case_map "
            "WHERE report_id <> representative_report_id ORDER BY report_id"
        )
        n_total = con.execute("SELECT COUNT(DISTINCT report_id) FROM core.event_reports").fetchone()[0]
        n_linked, n_cases = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT case_id) FROM out.faers_case_map "
            "WHERE duplicate_method = 'A_explicit_identifier'"
        ).fetchone()
        rejected = con.execute(
            "SELECT duplicate_method, COUNT(DISTINCT case_id), COUNT(*) FROM out.faers_case_map "
            "WHERE duplicate_method LIKE 'REJECTED%' GROUP BY 1 ORDER BY 1"
        ).fetchall()
        for method, n_groups, n_reps in rejected:
            _log(f"  {method}: {n_groups:,} groups ({n_reps:,} reports) kept as separate cases")
        n_excluded = con.execute("SELECT COUNT(*) FROM out.excluded_reports").fetchone()[0]

        con.execute("CREATE TABLE out.meta (key VARCHAR, value VARCHAR)")
        con.executemany(
            "INSERT INTO out.meta VALUES (?, ?)",
            [
                ["fingerprint", fingerprint()],
                ["build_version", str(BUILD_VERSION)],
                ["built_at", time.strftime("%Y-%m-%d %H:%M:%S")],
                ["source_db", str(config.DB_PATH)],
                ["reports_total", str(n_total)],
                ["reports_linked", str(n_linked)],
                ["multi_report_cases", str(n_cases)],
                ["reports_excluded", str(n_excluded)],
            ],
        )
    finally:
        con.execute("DETACH out")
        con.close()

    os.replace(tmp, path)
    _log(
        f"FAERS de-duplication ready ({time.time() - started:.0f}s): {n_total:,} reports, "
        f"{n_linked:,} in {n_cases:,} multi-report cases, {n_excluded:,} excluded "
        f"-> {n_total - n_excluded:,} cases ({100 * n_excluded / n_total:.1f}% fewer)"
    )
    return path


def ensure_built(rebuild: bool = False) -> Path:
    if rebuild or not is_current():
        return build()
    return dedup_db_path()


def attach(con) -> None:
    """Create TEMP VIEWs faers_event_drugs / _reactions / _reports /
    _patients: core.event_* minus non-representative reports (or plain
    core.event_* when config.DEDUPLICATE_REPORTS is False). Idempotent."""
    for t in EVENT_TABLES:
        db.drop_temp_object(con, f"faers_{t}")
    if not config.DEDUPLICATE_REPORTS:
        for t in EVENT_TABLES:
            con.execute(f"CREATE TEMP VIEW faers_{t} AS SELECT * FROM core.{t}")
        return

    path = ensure_built()
    attached = {r[0] for r in con.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
    if ATTACH_ALIAS not in attached:
        con.execute(f"ATTACH '{path.as_posix()}' AS {ATTACH_ALIAS} (READ_ONLY)")
    for t in EVENT_TABLES:
        con.execute(
            f"CREATE TEMP VIEW faers_{t} AS SELECT * FROM core.{t} "
            f"WHERE report_id NOT IN (SELECT report_id FROM {ATTACH_ALIAS}.excluded_reports)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    path = ensure_built(rebuild=args.rebuild)
    _log(f"{path} is current.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
