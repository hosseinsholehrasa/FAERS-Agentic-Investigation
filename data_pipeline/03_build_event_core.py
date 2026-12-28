#!/usr/bin/env python3

"""
STEP 3 - NORMALIZED EVENT CORE PARQUET BUILDER

Input:
    data/parquet/event/*.parquet

Input structure:
    one row = one FAERS report
    patient = VARCHAR containing JSON

Output:
    data/parquet/event_reports/
        one row per FAERS report; patient removed

    data/parquet/event_patients/
        one row per FAERS report/patient; complete patient_json retained

    data/parquet/event_drugs/
        one row per drug; complete drug_json retained

    data/parquet/event_reactions/
        one row per reaction; complete reaction_json retained

IMPORTANT
---------
This version processes MULTIPLE source Parquet files concurrently.

Example:

    --workers 4
    --threads-per-worker 4

means approximately:

    Worker 1 -> file A -> DuckDB up to 4 threads
    Worker 2 -> file B -> DuckDB up to 4 threads
    Worker 3 -> file C -> DuckDB up to 4 threads
    Worker 4 -> file D -> DuckDB up to 4 threads

So roughly 16 DuckDB execution threads can be active.

Each worker has its OWN DuckDB connection and OWN temp directory.

The build remains restartable:
    existing output Parquets are skipped.

Recommended full command:

python3 data_pipeline/03_build_event_core.py \
    --workers 4 \
    --threads-per-worker 4 \
    --memory-per-worker 16GB \
    --compact

Test first:

python3 data_pipeline/03_build_event_core.py \
    --workers 4 \
    --threads-per-worker 2 \
    --memory-per-worker 8GB \
    --limit-files 20
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import traceback

from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)

from pathlib import Path


# ============================================================
# PROJECT
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

LOCALDEPS = ROOT / ".localdeps"

if LOCALDEPS.exists():
    sys.path.insert(0, str(LOCALDEPS))

try:
    import duckdb
except ImportError as exc:
    raise SystemExit(
        "DuckDB is not installed.\n\n"
        "Install it with:\n"
        "  python3 -m pip install duckdb"
    ) from exc


# ============================================================
# DEFAULT PATHS
# ============================================================

DEFAULT_INPUT = (
    ROOT
    / "data"
    / "parquet"
    / "event"
)

DEFAULT_REPORT_OUTPUT = (
    ROOT
    / "data"
    / "parquet"
    / "event_reports"
)

DEFAULT_PATIENT_OUTPUT = (
    ROOT
    / "data"
    / "parquet"
    / "event_patients"
)

DEFAULT_DRUG_OUTPUT = (
    ROOT
    / "data"
    / "parquet"
    / "event_drugs"
)

DEFAULT_REACTION_OUTPUT = (
    ROOT
    / "data"
    / "parquet"
    / "event_reactions"
)

DEFAULT_TEMP = (
    ROOT
    / "data"
    / "duckdb"
    / "tmp_children"
)

DEFAULT_DB = (
    ROOT
    / "data"
    / "duckdb"
    / "openfda.duckdb"
)

DEFAULT_REPORT_COMPACT = (
    ROOT
    / "data"
    / "parquet"
    / "event_reports_compact"
)

DEFAULT_PATIENT_COMPACT = (
    ROOT
    / "data"
    / "parquet"
    / "event_patients_compact"
)

DEFAULT_DRUG_COMPACT = (
    ROOT
    / "data"
    / "parquet"
    / "event_drugs_compact"
)

DEFAULT_REACTION_COMPACT = (
    ROOT
    / "data"
    / "parquet"
    / "event_reactions_compact"
)


# ============================================================
# HELPERS
# ============================================================

def log(message: str = "") -> None:

    print(
        message,
        file=sys.stderr,
        flush=True,
    )


def sql_string(value: object) -> str:

    return (
        "'"
        + str(value).replace("'", "''")
        + "'"
    )


def format_time(seconds: float) -> str:

    if seconds < 60:
        return f"{seconds:.1f}s"

    if seconds < 3600:
        return f"{seconds / 60:.1f}m"

    return f"{seconds / 3600:.2f}h"


def file_size(path: Path) -> int:

    try:
        return path.stat().st_size
    except OSError:
        return 0


def human_size(size: int) -> str:

    if size >= 1024 ** 3:
        return f"{size / 1024**3:.2f} GiB"

    if size >= 1024 ** 2:
        return f"{size / 1024**2:.2f} MiB"

    if size >= 1024:
        return f"{size / 1024:.2f} KiB"

    return f"{size} B"


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Build report/patient/drug/reaction Parquets and register "
            "core.event_* views."
        )
    )

    parser.add_argument(
        "--input-directory",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--report-output-directory",
        type=Path,
        default=DEFAULT_REPORT_OUTPUT,
    )

    parser.add_argument(
        "--patient-output-directory",
        type=Path,
        default=DEFAULT_PATIENT_OUTPUT,
    )

    parser.add_argument(
        "--drug-output-directory",
        type=Path,
        default=DEFAULT_DRUG_OUTPUT,
    )

    parser.add_argument(
        "--reaction-output-directory",
        type=Path,
        default=DEFAULT_REACTION_OUTPUT,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help=(
            "Number of source Parquet files processed "
            "simultaneously. Default: 4"
        ),
    )

    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=4,
        help=(
            "DuckDB threads available to each worker. "
            "Default: 4"
        ),
    )

    parser.add_argument(
        "--memory-per-worker",
        default="16GB",
        help=(
            "DuckDB memory limit for each worker. "
            "Default: 16GB"
        ),
    )

    parser.add_argument(
        "--temp-directory",
        type=Path,
        default=DEFAULT_TEMP,
    )

    parser.add_argument(
        "--max-temp-size-per-worker",
        default="256GiB",
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
    )

    parser.add_argument(
        "--drugs-only",
        action="store_true",
    )

    parser.add_argument(
        "--reactions-only",
        action="store_true",
    )

    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help="DuckDB database where all four core.event_* views are created.",
    )

    parser.add_argument(
        "--compact",
        action="store_true",
        help=(
            "After all shard files are built successfully, compact them into "
            "larger Parquet files and point DuckDB views at the compact datasets."
        ),
    )

    parser.add_argument(
        "--compact-file-size",
        default=None,
        help=(
            "Legacy shortcut: use one target size for all compact datasets. "
            "If omitted, per-dataset defaults below are used."
        ),
    )

    parser.add_argument(
        "--report-compact-file-size",
        default="2GB",
        help="Target compact report Parquet size. Default: 2GB.",
    )

    parser.add_argument(
        "--patient-compact-file-size",
        default="4GB",
        help="Target compact patient Parquet size. Default: 4GB.",
    )

    parser.add_argument(
        "--drug-compact-file-size",
        default="4GB",
        help="Target compact drug Parquet size. Default: 4GB.",
    )

    parser.add_argument(
        "--reaction-compact-file-size",
        default="512MB",
        help="Target compact reaction Parquet size. Default: 512MB.",
    )

    parser.add_argument(
        "--compact-threads",
        type=int,
        default=8,
        help="DuckDB threads used during final compaction. Default: 8.",
    )

    parser.add_argument(
        "--report-compact-directory",
        type=Path,
        default=DEFAULT_REPORT_COMPACT,
    )

    parser.add_argument(
        "--patient-compact-directory",
        type=Path,
        default=DEFAULT_PATIENT_COMPACT,
    )

    parser.add_argument(
        "--drug-compact-directory",
        type=Path,
        default=DEFAULT_DRUG_COMPACT,
    )

    parser.add_argument(
        "--reaction-compact-directory",
        type=Path,
        default=DEFAULT_REACTION_COMPACT,
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error(
            "--workers must be >= 1"
        )

    if args.threads_per_worker < 1:
        parser.error(
            "--threads-per-worker must be >= 1"
        )

    if args.compact_threads < 1:
        parser.error(
            "--compact-threads must be >= 1"
        )

    if (
        args.drugs_only
        and args.reactions_only
    ):
        parser.error(
            "--drugs-only and --reactions-only "
            "cannot both be used."
        )

    return args


# ============================================================
# REPORT YEAR
# ============================================================

REPORT_YEAR_SQL = """
TRY_CAST(
    substr(
        coalesce(
            nullif(trim(receiptdate), ''),
            nullif(trim(receivedate), ''),
            nullif(trim(transmissiondate), '')
        ),
        1,
        4
    )
    AS INTEGER
)
"""


# ============================================================
# CONFIGURE ONE WORKER'S DUCKDB
# ============================================================

def configure_worker(
    con,
    threads: int,
    memory_limit: str,
    temp_directory: Path,
    max_temp_size: str,
):

    temp_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    con.execute(
        f"SET threads={int(threads)}"
    )

    con.execute(
        f"""
        SET memory_limit=
        {sql_string(memory_limit)}
        """
    )

    con.execute(
        f"""
        SET temp_directory=
        {sql_string(temp_directory.as_posix())}
        """
    )

    con.execute(
        f"""
        SET max_temp_directory_size=
        {sql_string(max_temp_size)}
        """
    )

    con.execute(
        "SET preserve_insertion_order=false"
    )



# ============================================================
# REPORT BUILDER
# ============================================================

def build_reports(
    con,
    source_file: Path,
    output_file: Path,
):

    source = sql_string(source_file.as_posix())
    output = sql_string(output_file.as_posix())

    sql = f"""
    COPY (
        SELECT
            * EXCLUDE (patient),
            CAST(safetyreportid AS VARCHAR) AS report_id,
            {REPORT_YEAR_SQL} AS report_year
        FROM read_parquet({source})
    )
    TO {output}
    (
        FORMAT PARQUET,
        COMPRESSION ZSTD,
        ROW_GROUP_SIZE 100000
    )
    """

    con.execute(sql)


# ============================================================
# PATIENT BUILDER
# ============================================================

def build_patients(
    con,
    source_file: Path,
    output_file: Path,
):

    source = sql_string(source_file.as_posix())
    output = sql_string(output_file.as_posix())

    sql = f"""
    COPY (
        WITH p AS (
            SELECT
                CAST(safetyreportid AS VARCHAR) AS report_id,
                {REPORT_YEAR_SQL} AS report_year,
                TRY_CAST(patient AS JSON) AS patient_json
            FROM read_parquet({source})
            WHERE patient IS NOT NULL
        )
        SELECT
            report_id,
            report_year,

            json_extract_string(
                patient_json,
                '$.patientonsetage'
            ) AS patient_onset_age,

            json_extract_string(
                patient_json,
                '$.patientonsetageunit'
            ) AS patient_onset_age_unit,

            json_extract_string(
                patient_json,
                '$.gestationperiod'
            ) AS gestation_period,

            json_extract_string(
                patient_json,
                '$.gestationperiodunit'
            ) AS gestation_period_unit,

            json_extract_string(
                patient_json,
                '$.patientweight'
            ) AS patient_weight,

            json_extract_string(
                patient_json,
                '$.patientsex'
            ) AS patient_sex,

            CAST(
                json_extract(
                    patient_json,
                    '$.patientdeath'
                )
                AS VARCHAR
            ) AS patient_death_json,

            CAST(patient_json AS VARCHAR) AS patient_json

        FROM p
    )
    TO {output}
    (
        FORMAT PARQUET,
        COMPRESSION ZSTD,
        ROW_GROUP_SIZE 100000
    )
    """

    con.execute(sql)


# ============================================================
# DRUG BUILDER
# ============================================================

def build_drugs(
    con,
    source_file: Path,
    output_file: Path,
):

    source = sql_string(
        source_file.as_posix()
    )

    output = sql_string(
        output_file.as_posix()
    )

    sql = f"""
    COPY (

        WITH source_reports AS (

            SELECT

                CAST(
                    safetyreportid
                    AS VARCHAR
                ) AS report_id,

                {REPORT_YEAR_SQL}
                    AS report_year,

                TRY_CAST(
                    patient AS JSON
                ) AS patient_json

            FROM read_parquet(
                {source}
            )

            WHERE patient IS NOT NULL

        ),

        drug_objects AS (

            SELECT

                r.report_id,
                r.report_year,

                TRY_CAST(
                    j.key AS INTEGER
                ) + 1
                    AS drug_index,

                j.value
                    AS drug_object

            FROM source_reports r,

            LATERAL json_each(
                r.patient_json,
                '$.drug'
            ) AS j

        )

        SELECT

            -- REPORT
            report_id,
            report_year,
            drug_index,

            -- BASIC DRUG INFORMATION
            json_extract_string(
                drug_object,
                '$.drugcharacterization'
            ) AS drugcharacterization,

            json_extract_string(
                drug_object,
                '$.medicinalproduct'
            ) AS medicinalproduct,

            json_extract_string(
                drug_object,
                '$.drugindication'
            ) AS drugindication,

            -- DOSAGE
            json_extract_string(
                drug_object,
                '$.drugdosagetext'
            ) AS drugdosagetext,

            json_extract_string(
                drug_object,
                '$.drugstructuredosagenumb'
            ) AS drugstructuredosagenumb,

            json_extract_string(
                drug_object,
                '$.drugstructuredosageunit'
            ) AS drugstructuredosageunit,

            json_extract_string(
                drug_object,
                '$.drugseparatedosagenumb'
            ) AS drugseparatedosagenumb,

            json_extract_string(
                drug_object,
                '$.drugintervaldosageunitnumb'
            ) AS drugintervaldosageunitnumb,

            json_extract_string(
                drug_object,
                '$.drugintervaldosagedefinition'
            ) AS drugintervaldosagedefinition,

            json_extract_string(
                drug_object,
                '$.drugcumulativedosagenumb'
            ) AS drugcumulativedosagenumb,

            json_extract_string(
                drug_object,
                '$.drugcumulativedosageunit'
            ) AS drugcumulativedosageunit,

            json_extract_string(
                drug_object,
                '$.drugdosageform'
            ) AS drugdosageform,

            -- ROUTE
            json_extract_string(
                drug_object,
                '$.drugadministrationroute'
            ) AS drugadministrationroute,

            -- DATES
            json_extract_string(
                drug_object,
                '$.drugstartdateformat'
            ) AS drugstartdateformat,

            json_extract_string(
                drug_object,
                '$.drugstartdate'
            ) AS drugstartdate,

            json_extract_string(
                drug_object,
                '$.drugenddateformat'
            ) AS drugenddateformat,

            json_extract_string(
                drug_object,
                '$.drugenddate'
            ) AS drugenddate,

            -- IDENTIFICATION
            json_extract_string(
                drug_object,
                '$.drugbatchnumb'
            ) AS drugbatchnumb,

            json_extract_string(
                drug_object,
                '$.drugauthorizationnumb'
            ) AS drugauthorizationnumb,

            -- ACTION
            json_extract_string(
                drug_object,
                '$.actiondrug'
            ) AS actiondrug,

            json_extract_string(
                drug_object,
                '$.drugrecurreadministration'
            ) AS drugrecurreadministration,

            -- NESTED DATA
            CAST(
                json_extract(
                    drug_object,
                    '$.activesubstance'
                )
                AS VARCHAR
            ) AS activesubstance_json,

            CAST(
                json_extract(
                    drug_object,
                    '$.openfda'
                )
                AS VARCHAR
            ) AS openfda_json,

            CAST(
                json_extract(
                    drug_object,
                    '$.drugrecurrence'
                )
                AS VARCHAR
            ) AS drugrecurrence_json,

            -- COMPLETE DRUG
            CAST(
                drug_object
                AS VARCHAR
            ) AS drug_json

        FROM drug_objects

    )

    TO {output}

    (
        FORMAT PARQUET,
        COMPRESSION ZSTD,
        ROW_GROUP_SIZE 100000
    )
    """

    con.execute(sql)


# ============================================================
# REACTION BUILDER
# ============================================================

def build_reactions(
    con,
    source_file: Path,
    output_file: Path,
):

    source = sql_string(
        source_file.as_posix()
    )

    output = sql_string(
        output_file.as_posix()
    )

    sql = f"""
    COPY (

        WITH source_reports AS (

            SELECT

                CAST(
                    safetyreportid
                    AS VARCHAR
                ) AS report_id,

                {REPORT_YEAR_SQL}
                    AS report_year,

                TRY_CAST(
                    patient AS JSON
                ) AS patient_json

            FROM read_parquet(
                {source}
            )

            WHERE patient IS NOT NULL

        ),

        reaction_objects AS (

            SELECT

                r.report_id,
                r.report_year,

                TRY_CAST(
                    j.key AS INTEGER
                ) + 1
                    AS reaction_index,

                j.value
                    AS reaction_object

            FROM source_reports r,

            LATERAL json_each(
                r.patient_json,
                '$.reaction'
            ) AS j

        )

        SELECT

            report_id,
            report_year,
            reaction_index,

            json_extract_string(
                reaction_object,
                '$.reactionmeddrapt'
            ) AS reactionmeddrapt,

            json_extract_string(
                reaction_object,
                '$.reactionmeddraversionpt'
            ) AS reactionmeddraversionpt,

            json_extract_string(
                reaction_object,
                '$.reactionoutcome'
            ) AS reactionoutcome,

            CAST(
                reaction_object
                AS VARCHAR
            ) AS reaction_json

        FROM reaction_objects

    )

    TO {output}

    (
        FORMAT PARQUET,
        COMPRESSION ZSTD,
        ROW_GROUP_SIZE 100000
    )
    """

    con.execute(sql)


# ============================================================
# OUTPUT ROW COUNT
# ============================================================

def parquet_count(
    con,
    path: Path,
) -> int:

    if not path.exists():
        return 0

    return int(
        con.execute(
            f"""
            SELECT count(*)
            FROM read_parquet(
                {sql_string(path.as_posix())}
            )
            """
        ).fetchone()[0]
    )


# ============================================================
# WORKER
# ============================================================

def process_one_file(task):

    (
        source_file_string,
        input_directory_string,
        report_output_directory_string,
        patient_output_directory_string,
        drug_output_directory_string,
        reaction_output_directory_string,
        temp_root_string,
        worker_threads,
        worker_memory,
        max_temp_size,
        rebuild,
        build_report_data,
        build_patient_data,
        build_drug_data,
        build_reaction_data,
    ) = task

    started = time.time()

    source_file = Path(
        source_file_string
    )

    input_directory = Path(
        input_directory_string
    )

    report_output_directory = Path(
        report_output_directory_string
    )

    patient_output_directory = Path(
        patient_output_directory_string
    )

    drug_output_directory = Path(
        drug_output_directory_string
    )

    reaction_output_directory = Path(
        reaction_output_directory_string
    )

    temp_root = Path(
        temp_root_string
    )


    # --------------------------------------------------------
    # Output name
    # --------------------------------------------------------

    relative = source_file.relative_to(
        input_directory
    )

    safe_name = "__".join(
        relative.parts
    )

    if safe_name.endswith(
        ".parquet"
    ):
        safe_name = safe_name[:-8]


    report_output = (
        report_output_directory
        / f"{safe_name}__reports.parquet"
    )

    patient_output = (
        patient_output_directory
        / f"{safe_name}__patients.parquet"
    )

    drug_output = (
        drug_output_directory
        / f"{safe_name}__drugs.parquet"
    )

    reaction_output = (
        reaction_output_directory
        / f"{safe_name}__reactions.parquet"
    )


    # --------------------------------------------------------
    # Separate temp directory per OS process
    # --------------------------------------------------------

    worker_temp = (
        temp_root
        / f"worker_{os.getpid()}"
    )

    worker_temp.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # Every worker gets its own DuckDB connection
    # --------------------------------------------------------

    con = duckdb.connect(
        ":memory:"
    )

    configure_worker(
        con,
        threads=worker_threads,
        memory_limit=worker_memory,
        temp_directory=worker_temp,
        max_temp_size=max_temp_size,
    )


    result = {
        "source": source_file.name,

        "report_status": "NOT_REQUESTED",
        "report_rows": 0,
        "report_size": 0,
        "report_seconds": 0.0,

        "patient_status": "NOT_REQUESTED",
        "patient_rows": 0,
        "patient_size": 0,
        "patient_seconds": 0.0,

        "drug_status": "NOT_REQUESTED",
        "drug_rows": 0,
        "drug_size": 0,
        "drug_seconds": 0.0,

        "reaction_status": "NOT_REQUESTED",
        "reaction_rows": 0,
        "reaction_size": 0,
        "reaction_seconds": 0.0,

        "seconds": 0.0,
        "error": None,
    }


    try:

        # ====================================================
        # REPORTS
        # ====================================================

        if build_report_data:

            report_started = time.time()

            if report_output.exists() and not rebuild:
                result["report_status"] = "SKIP"
            else:
                report_tmp = Path(
                    str(report_output) + f".tmp.{os.getpid()}"
                )

                if report_tmp.exists():
                    report_tmp.unlink()

                if rebuild and report_output.exists():
                    report_output.unlink()

                build_reports(
                    con,
                    source_file,
                    report_tmp,
                )

                parquet_count(con, report_tmp)

                os.replace(
                    report_tmp,
                    report_output,
                )

                result["report_status"] = "BUILT"

            result["report_rows"] = parquet_count(
                con,
                report_output,
            )
            result["report_size"] = file_size(
                report_output
            )
            result["report_seconds"] = (
                time.time() - report_started
            )


        # ====================================================
        # PATIENTS
        # ====================================================

        if build_patient_data:

            patient_started = time.time()

            if patient_output.exists() and not rebuild:
                result["patient_status"] = "SKIP"
            else:
                patient_tmp = Path(
                    str(patient_output) + f".tmp.{os.getpid()}"
                )

                if patient_tmp.exists():
                    patient_tmp.unlink()

                if rebuild and patient_output.exists():
                    patient_output.unlink()

                build_patients(
                    con,
                    source_file,
                    patient_tmp,
                )

                parquet_count(con, patient_tmp)

                os.replace(
                    patient_tmp,
                    patient_output,
                )

                result["patient_status"] = "BUILT"

            result["patient_rows"] = parquet_count(
                con,
                patient_output,
            )
            result["patient_size"] = file_size(
                patient_output
            )
            result["patient_seconds"] = (
                time.time() - patient_started
            )


        # ====================================================
        # DRUGS
        # ====================================================

        if build_drug_data:

            drug_started = time.time()

            if (
                drug_output.exists()
                and not rebuild
            ):

                result["drug_status"] = "SKIP"

            else:

                # ------------------------------------------------
                # Write to temporary output first.
                #
                # This prevents a killed worker from leaving an
                # incomplete file that looks "finished".
                # ------------------------------------------------

                drug_tmp = Path(
                    str(drug_output)
                    + f".tmp.{os.getpid()}"
                )

                if drug_tmp.exists():
                    drug_tmp.unlink()

                if (
                    rebuild
                    and drug_output.exists()
                ):
                    drug_output.unlink()

                build_drugs(
                    con,
                    source_file,
                    drug_tmp,
                )

                # Validate before publishing.
                parquet_count(
                    con,
                    drug_tmp,
                )

                os.replace(
                    drug_tmp,
                    drug_output,
                )

                result["drug_status"] = "BUILT"


            result["drug_rows"] = parquet_count(
                con,
                drug_output,
            )

            result["drug_size"] = file_size(
                drug_output
            )

            result["drug_seconds"] = (
                time.time()
                - drug_started
            )


        # ====================================================
        # REACTIONS
        # ====================================================

        if build_reaction_data:

            reaction_started = time.time()

            if (
                reaction_output.exists()
                and not rebuild
            ):

                result["reaction_status"] = "SKIP"

            else:

                reaction_tmp = Path(
                    str(reaction_output)
                    + f".tmp.{os.getpid()}"
                )

                if reaction_tmp.exists():
                    reaction_tmp.unlink()

                if (
                    rebuild
                    and reaction_output.exists()
                ):
                    reaction_output.unlink()

                build_reactions(
                    con,
                    source_file,
                    reaction_tmp,
                )

                parquet_count(
                    con,
                    reaction_tmp,
                )

                os.replace(
                    reaction_tmp,
                    reaction_output,
                )

                result[
                    "reaction_status"
                ] = "BUILT"


            result[
                "reaction_rows"
            ] = parquet_count(
                con,
                reaction_output,
            )

            result[
                "reaction_size"
            ] = file_size(
                reaction_output
            )

            result[
                "reaction_seconds"
            ] = (
                time.time()
                - reaction_started
            )


    except Exception:

        result["error"] = (
            traceback.format_exc()
        )


    finally:

        try:
            con.close()
        except Exception:
            pass


    result["seconds"] = (
        time.time()
        - started
    )

    return result



# ============================================================
# FINAL COMPACTION
# ============================================================

def compact_dataset(
    source_directory: Path,
    compact_directory: Path,
    temp_directory: Path,
    threads: int,
    file_size: str,
    label: str,
) -> None:
    """
    Rewrite many shard Parquets into a much smaller set of larger Parquets.

    FILE_SIZE_BYTES is a target, not an exact file count. This is preferable
    to forcing exactly 4 files because the final dataset size can vary widely.
    """

    source_glob = (
        source_directory
        / "*.parquet"
    ).as_posix()

    if not list(source_directory.glob("*.parquet")):
        log(f"COMPACT {label}: no source Parquets found; skipping.")
        return

    if compact_directory.exists():
        shutil.rmtree(compact_directory)

    compact_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    compact_temp = (
        temp_directory
        / f"compact_{label.lower()}"
    )

    compact_temp.mkdir(
        parents=True,
        exist_ok=True,
    )

    con = duckdb.connect(":memory:")

    try:
        con.execute(
            f"SET threads={int(threads)}"
        )
        con.execute(
            "SET preserve_insertion_order=false"
        )
        con.execute(
            f"SET temp_directory={sql_string(compact_temp.as_posix())}"
        )

        started = time.time()

        log(
            f"COMPACT {label:<10} target file size {file_size} ..."
        )

        con.execute(
            f"""
            COPY (
                SELECT *
                FROM read_parquet(
                    {sql_string(source_glob)},
                    union_by_name = true
                )
            )
            TO {sql_string(compact_directory.as_posix())}
            (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                ROW_GROUP_SIZE 250000,
                FILE_SIZE_BYTES {sql_string(file_size)},
                PER_THREAD_OUTPUT TRUE
            )
            """
        )

        files = sorted(
            compact_directory.glob("*.parquet")
        )

        total_bytes = sum(
            file_size_fn.stat().st_size
            for file_size_fn in files
        )

        log(
            f"COMPACT {label:<10} DONE "
            f"{len(files):,} files, "
            f"{human_size(total_bytes)} "
            f"[{format_time(time.time() - started)}]"
        )

    finally:
        con.close()


# ============================================================
# DUCKDB VIEW REGISTRATION
# ============================================================

def relation_type(
    con,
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


def drop_view_if_exists(
    con,
    schema: str,
    name: str,
) -> None:
    """
    Drop an existing VIEW.

    For safety, this function refuses to drop a physical BASE TABLE.
    That prevents this Step 3 script from accidentally deleting the old
    physical core.event_reports/core.event_patients tables if they were
    not moved or dropped first.
    """

    kind = relation_type(
        con,
        schema,
        name,
    )

    if kind is None:
        return

    relation = (
        '"' + schema.replace('"', '""') + '"'
        + "."
        + '"' + name.replace('"', '""') + '"'
    )

    if "VIEW" in kind.upper():
        con.execute(
            f"DROP VIEW {relation}"
        )
        return

    raise RuntimeError(
        f"{schema}.{name} exists as a physical table ({kind}). "
        "Step 3 will not delete it automatically. "
        "Move or drop it manually, then rerun Step 3."
    )


def cleanup_old_parquet_views(
    con,
) -> None:
    """
    Remove parquet.event_* views if present.
    The final architecture uses core.event_* only.
    """

    old_names = (
        "event_reports",
        "event_patients",
        "event_drugs",
        "event_reactions",
    )

    for name in old_names:
        kind = relation_type(
            con,
            "parquet",
            name,
        )

        if kind is None:
            continue

        if "VIEW" in kind.upper():
            con.execute(
                f'DROP VIEW "parquet"."{name}"'
            )
            log(
                f"DROP old view parquet.{name}"
            )

    # Drop the old schema only when it is now empty.
    schema_exists = con.execute(
        """
        SELECT count(*)
        FROM information_schema.schemata
        WHERE schema_name = 'parquet'
        """
    ).fetchone()[0]

    if schema_exists:
        remaining = con.execute(
            """
            SELECT count(*)
            FROM information_schema.tables
            WHERE table_schema = 'parquet'
            """
        ).fetchone()[0]

        if remaining == 0:
            con.execute(
                'DROP SCHEMA "parquet"'
            )
            log(
                "DROP empty schema parquet"
            )


def create_duckdb_views(
    db_path: Path,
    report_directory: Path,
    patient_directory: Path,
    drug_directory: Path,
    reaction_directory: Path,
    build_report_data: bool,
    build_patient_data: bool,
    build_drug_data: bool,
    build_reaction_data: bool,
) -> None:
    """
    Register the FINAL Parquet datasets only as:

        core.event_reports
        core.event_patients
        core.event_drugs
        core.event_reactions

    No parquet.* namespace is created.

    If a parquet.* namespace exists,
    its event_* views are removed.
    """

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log("")
    log("=" * 80)
    log("REGISTERING DUCKDB CORE VIEWS")
    log("=" * 80)
    log(f"DuckDB: {db_path}")

    con = duckdb.connect(
        str(db_path)
    )

    try:
        con.execute(
            "CREATE SCHEMA IF NOT EXISTS core"
        )

        # Remove obsolete parquet.event_* views from older versions.
        cleanup_old_parquet_views(
            con
        )

        datasets = [
            (
                "event_reports",
                report_directory,
                build_report_data,
            ),
            (
                "event_patients",
                patient_directory,
                build_patient_data,
            ),
            (
                "event_drugs",
                drug_directory,
                build_drug_data,
            ),
            (
                "event_reactions",
                reaction_directory,
                build_reaction_data,
            ),
        ]

        for name, directory, enabled in datasets:

            if not enabled:
                continue

            files = sorted(
                directory.glob(
                    "*.parquet"
                )
            )

            if not files:
                raise RuntimeError(
                    f"No Parquet files found for core.{name} in:\n"
                    f"  {directory}"
                )

            glob_path = (
                directory
                / "*.parquet"
            ).as_posix()

            # Safe: drops an old VIEW, but refuses to delete a BASE TABLE.
            drop_view_if_exists(
                con,
                "core",
                name,
            )

            con.execute(
                f"""
                CREATE VIEW core.{name} AS
                SELECT *
                FROM read_parquet(
                    {sql_string(glob_path)},
                    union_by_name = true
                )
                """
            )

            log(
                f"VIEW core.{name} -> {glob_path}"
            )

        # Final validation.
        expected = [
            name
            for name, _, enabled in datasets
            if enabled
        ]

        for name in expected:
            kind = relation_type(
                con,
                "core",
                name,
            )

            if kind is None or "VIEW" not in kind.upper():
                raise RuntimeError(
                    f"core.{name} was not registered as a VIEW."
                )

        log("")
        log(
            "All requested core.event_* relations are Parquet-backed VIEWs."
        )

    finally:
        con.close()


# ============================================================
# MAIN
# ============================================================

def main() -> int:

    args = parse_args()


    input_directory = (
        args
        .input_directory
        .expanduser()
        .resolve()
    )

    report_output_directory = (
        args
        .report_output_directory
        .expanduser()
        .resolve()
    )

    patient_output_directory = (
        args
        .patient_output_directory
        .expanduser()
        .resolve()
    )

    drug_output_directory = (
        args
        .drug_output_directory
        .expanduser()
        .resolve()
    )

    reaction_output_directory = (
        args
        .reaction_output_directory
        .expanduser()
        .resolve()
    )

    temp_directory = (
        args
        .temp_directory
        .expanduser()
        .resolve()
    )

    db_path = (
        args
        .db
        .expanduser()
        .resolve()
    )

    report_compact_directory = (
        args
        .report_compact_directory
        .expanduser()
        .resolve()
    )

    patient_compact_directory = (
        args
        .patient_compact_directory
        .expanduser()
        .resolve()
    )

    drug_compact_directory = (
        args
        .drug_compact_directory
        .expanduser()
        .resolve()
    )

    reaction_compact_directory = (
        args
        .reaction_compact_directory
        .expanduser()
        .resolve()
    )


    # --------------------------------------------------------
    # Validate paths
    # --------------------------------------------------------

    if not input_directory.exists():

        raise SystemExit(
            "Input directory does not exist:\n"
            f"{input_directory}"
        )


    report_output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    patient_output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    drug_output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    reaction_output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_directory.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # Source files
    # --------------------------------------------------------

    source_files = sorted(
        input_directory.rglob(
            "*.parquet"
        )
    )

    if args.limit_files is not None:

        source_files = source_files[
            :args.limit_files
        ]


    if not source_files:

        raise SystemExit(
            "No Parquet files found."
        )


    build_report_data = True
    build_patient_data = True

    build_drug_data = (
        not args.reactions_only
    )

    build_reaction_data = (
        not args.drugs_only
    )


    # --------------------------------------------------------
    # Information
    # --------------------------------------------------------

    disk = shutil.disk_usage(
        drug_output_directory
    )

    cpu_count = (
        os.cpu_count()
        or 1
    )

    requested_threads = (
        args.workers
        * args.threads_per_worker
    )


    log("=" * 80)
    log(
        "STEP 3 - NORMALIZED EVENT CORE PARQUET BUILDER"
    )
    log("=" * 80)

    log(
        f"Input              : "
        f"{input_directory}"
    )

    log(
        f"Report output      : "
        f"{report_output_directory}"
    )

    log(
        f"Patient output     : "
        f"{patient_output_directory}"
    )

    log(
        f"Drug output        : "
        f"{drug_output_directory}"
    )

    log(
        f"Reaction output    : "
        f"{reaction_output_directory}"
    )

    log(
        f"Source files       : "
        f"{len(source_files):,}"
    )

    log(
        f"Workers            : "
        f"{args.workers}"
    )

    log(
        f"Threads / worker   : "
        f"{args.threads_per_worker}"
    )

    log(
        f"Potential threads  : "
        f"{requested_threads}"
    )

    log(
        f"Detected CPUs      : "
        f"{cpu_count}"
    )

    log(
        f"Memory / worker    : "
        f"{args.memory_per_worker}"
    )

    log(
        f"Temp root          : "
        f"{temp_directory}"
    )

    log(
        f"Disk free          : "
        f"{disk.free / 1024**3:,.2f} GiB"
    )

    log(
        f"Build reports      : "
        f"{build_report_data}"
    )

    log(
        f"Build patients     : "
        f"{build_patient_data}"
    )

    log(
        f"Build drugs        : "
        f"{build_drug_data}"
    )

    log(
        f"Build reactions    : "
        f"{build_reaction_data}"
    )

    log(
        f"Compact after build: "
        f"{args.compact}"
    )

    if args.compact_file_size:
        args.report_compact_file_size = args.compact_file_size
        args.patient_compact_file_size = args.compact_file_size
        args.drug_compact_file_size = args.compact_file_size
        args.reaction_compact_file_size = args.compact_file_size

    if args.compact:
        log(
            "Compact targets    : "
            f"reports={args.report_compact_file_size}, "
            f"patients={args.patient_compact_file_size}, "
            f"drugs={args.drug_compact_file_size}, "
            f"reactions={args.reaction_compact_file_size}"
        )

    log(
        f"DuckDB views DB    : "
        f"{db_path}"
    )

    if requested_threads > cpu_count:

        log("")
        log(
            "WARNING: workers × threads-per-worker "
            "is greater than detected CPU count."
        )

    log("")


    # --------------------------------------------------------
    # Tasks
    # --------------------------------------------------------

    tasks = []

    for source_file in source_files:

        tasks.append(
            (
                str(source_file),
                str(input_directory),
                str(report_output_directory),
                str(patient_output_directory),
                str(drug_output_directory),
                str(reaction_output_directory),
                str(temp_directory),
                args.threads_per_worker,
                args.memory_per_worker,
                args.max_temp_size_per_worker,
                args.rebuild,
                build_report_data,
                build_patient_data,
                build_drug_data,
                build_reaction_data,
            )
        )


    # --------------------------------------------------------
    # Totals
    # --------------------------------------------------------

    global_started = time.time()

    completed = 0

    total_report_rows = 0
    total_patient_rows = 0
    total_drug_rows = 0
    total_reaction_rows = 0

    report_built = 0
    report_skipped = 0
    patient_built = 0
    patient_skipped = 0

    drug_built = 0
    drug_skipped = 0

    reaction_built = 0
    reaction_skipped = 0

    failures = 0


    # ========================================================
    # CONCURRENT PROCESSING
    # ========================================================

    with ProcessPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = {
            executor.submit(
                process_one_file,
                task,
            ): task[0]

            for task in tasks
        }


        for future in as_completed(
            futures
        ):

            completed += 1

            source = futures[
                future
            ]


            try:

                result = future.result()

            except Exception:

                failures += 1

                log(
                    f"[{completed:04d}/"
                    f"{len(tasks):04d}] "
                    f"FAILED {Path(source).name}"
                )

                log(
                    traceback.format_exc()
                )

                continue


            # ------------------------------------------------
            # Error inside worker
            # ------------------------------------------------

            if result["error"]:

                failures += 1

                log(
                    f"[{completed:04d}/"
                    f"{len(tasks):04d}] "
                    f"FAILED {result['source']}"
                )

                log(
                    result["error"]
                )

                continue


            # ------------------------------------------------
            # Accumulate
            # ------------------------------------------------

            total_report_rows += result["report_rows"]
            total_patient_rows += result["patient_rows"]

            total_drug_rows += (
                result["drug_rows"]
            )

            total_reaction_rows += (
                result["reaction_rows"]
            )


            if result["report_status"] == "BUILT":
                report_built += 1
            elif result["report_status"] == "SKIP":
                report_skipped += 1

            if result["patient_status"] == "BUILT":
                patient_built += 1
            elif result["patient_status"] == "SKIP":
                patient_skipped += 1

            if (
                result["drug_status"]
                == "BUILT"
            ):
                drug_built += 1

            elif (
                result["drug_status"]
                == "SKIP"
            ):
                drug_skipped += 1


            if (
                result["reaction_status"]
                == "BUILT"
            ):
                reaction_built += 1

            elif (
                result["reaction_status"]
                == "SKIP"
            ):
                reaction_skipped += 1


            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            elapsed = (
                time.time()
                - global_started
            )

            avg = (
                elapsed
                / completed
            )

            remaining = (
                len(tasks)
                - completed
            )

            # Multiple workers are active, so this is only a
            # rough ETA.
            eta = (
                avg
                * remaining
                / max(
                    1,
                    args.workers,
                )
            )

            pct = (
                completed
                / len(tasks)
                * 100
            )


            log(
                f"[{completed:04d}/"
                f"{len(tasks):04d}] "
                f"{pct:6.2f}% "
                f"{result['source']}"
            )


            if build_report_data:
                log(
                    f"       REPORTS   "
                    f"{result['report_status']:<5} "
                    f"{result['report_rows']:>10,} rows "
                    f"{human_size(result['report_size']):>10} "
                    f"{format_time(result['report_seconds'])}"
                )

            if build_patient_data:
                log(
                    f"       PATIENTS  "
                    f"{result['patient_status']:<5} "
                    f"{result['patient_rows']:>10,} rows "
                    f"{human_size(result['patient_size']):>10} "
                    f"{format_time(result['patient_seconds'])}"
                )

            if build_drug_data:

                log(
                    f"       DRUGS     "
                    f"{result['drug_status']:<5} "
                    f"{result['drug_rows']:>10,} rows "
                    f"{human_size(result['drug_size']):>10} "
                    f"{format_time(result['drug_seconds'])}"
                )


            if build_reaction_data:

                log(
                    f"       REACTIONS "
                    f"{result['reaction_status']:<5} "
                    f"{result['reaction_rows']:>10,} rows "
                    f"{human_size(result['reaction_size']):>10} "
                    f"{format_time(result['reaction_seconds'])}"
                )


            log(
                f"       elapsed "
                f"{format_time(elapsed)} | "
                f"rough ETA "
                f"{format_time(eta)} | "
                f"failures {failures}"
            )

            log("")


    # ========================================================
    # COMPLETE
    # ========================================================

    elapsed = (
        time.time()
        - global_started
    )


    log("=" * 80)
    log("COMPLETE")
    log("=" * 80)

    log(
        f"Elapsed                 : "
        f"{format_time(elapsed)}"
    )

    log(
        f"Files processed         : "
        f"{completed:,}"
    )

    log(
        f"Failures                : "
        f"{failures:,}"
    )

    log("")

    log(
        f"Report Parquets built   : "
        f"{report_built:,}"
    )

    log(
        f"Report Parquets skipped : "
        f"{report_skipped:,}"
    )

    log(
        f"Report rows seen        : "
        f"{total_report_rows:,}"
    )

    log("")

    log(
        f"Patient Parquets built  : "
        f"{patient_built:,}"
    )

    log(
        f"Patient files skipped   : "
        f"{patient_skipped:,}"
    )

    log(
        f"Patient rows seen       : "
        f"{total_patient_rows:,}"
    )

    log("")

    log(
        f"Drug Parquets built     : "
        f"{drug_built:,}"
    )

    log(
        f"Drug Parquets skipped   : "
        f"{drug_skipped:,}"
    )

    log(
        f"Drug rows seen          : "
        f"{total_drug_rows:,}"
    )

    log("")

    log(
        f"Reaction Parquets built : "
        f"{reaction_built:,}"
    )

    log(
        f"Reaction files skipped  : "
        f"{reaction_skipped:,}"
    )

    log(
        f"Reaction rows seen      : "
        f"{total_reaction_rows:,}"
    )

    log("")

    log(
        "Report dataset:"
    )

    log(
        f"  {report_output_directory}"
    )

    log("")

    log(
        "Patient dataset:"
    )

    log(
        f"  {patient_output_directory}"
    )

    log("")

    log(
        "Drug dataset:"
    )

    log(
        f"  {drug_output_directory}"
    )

    log("")

    log(
        "Reaction dataset:"
    )

    log(
        f"  {reaction_output_directory}"
    )


    if failures:

        log("")
        log(
            "Some files failed. Re-run the SAME command."
        )

        log(
            "Successfully completed output files will "
            "be skipped."
        )

        log(
            "Compaction and DuckDB view registration were not run "
            "because the shard build is incomplete."
        )

        return 1


    # ========================================================
    # OPTIONAL COMPACTION
    # ========================================================

    final_report_directory = report_output_directory
    final_patient_directory = patient_output_directory

    final_drug_directory = (
        drug_output_directory
    )

    final_reaction_directory = (
        reaction_output_directory
    )

    if args.compact:

        log("")
        log("=" * 80)
        log("FINAL PARQUET COMPACTION")
        log("=" * 80)

        if build_report_data:
            compact_dataset(
                source_directory=report_output_directory,
                compact_directory=report_compact_directory,
                temp_directory=temp_directory,
                threads=args.compact_threads,
                file_size=args.report_compact_file_size,
                label="REPORTS",
            )
            final_report_directory = report_compact_directory

        if build_patient_data:
            compact_dataset(
                source_directory=patient_output_directory,
                compact_directory=patient_compact_directory,
                temp_directory=temp_directory,
                threads=args.compact_threads,
                file_size=args.patient_compact_file_size,
                label="PATIENTS",
            )
            final_patient_directory = patient_compact_directory

        if build_drug_data:

            compact_dataset(
                source_directory=drug_output_directory,
                compact_directory=drug_compact_directory,
                temp_directory=temp_directory,
                threads=args.compact_threads,
                file_size=args.drug_compact_file_size,
                label="DRUGS",
            )

            final_drug_directory = (
                drug_compact_directory
            )

        if build_reaction_data:

            compact_dataset(
                source_directory=reaction_output_directory,
                compact_directory=reaction_compact_directory,
                temp_directory=temp_directory,
                threads=args.compact_threads,
                file_size=args.reaction_compact_file_size,
                label="REACTIONS",
            )

            final_reaction_directory = (
                reaction_compact_directory
            )


    # ========================================================
    # REGISTER FINAL DATASETS AS DUCKDB VIEWS
    # ========================================================

    create_duckdb_views(
        db_path=db_path,
        report_directory=final_report_directory,
        patient_directory=final_patient_directory,
        drug_directory=final_drug_directory,
        reaction_directory=final_reaction_directory,
        build_report_data=build_report_data,
        build_patient_data=build_patient_data,
        build_drug_data=build_drug_data,
        build_reaction_data=build_reaction_data,
    )

    log("")
    log("READY FOR SQL:")
    log("  SELECT * FROM core.event_reports LIMIT 10;")
    log("  SELECT * FROM core.event_patients LIMIT 10;")
    if build_drug_data:
        log("  SELECT * FROM core.event_drugs LIMIT 10;")
    if build_reaction_data:
        log("  SELECT * FROM core.event_reactions LIMIT 10;")

    return 0


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":

    raise SystemExit(
        main()
    )


# python3 data_pipeline/03_build_event_core.py \
#   --workers 8 \
#   --threads-per-worker 8 \
#   --memory-per-worker 16GB \
#   --compact \
#   --compact-threads 8