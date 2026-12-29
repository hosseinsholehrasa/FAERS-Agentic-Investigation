#!/usr/bin/env python3
"""Stage 1: statistical candidate signals. No LLM.

Each target drug of the cohort is screened against every co-reported reaction. Background
co-medications are not screened.

    a = reports with the drug for a cohort indication, with the reaction
    b = reports with the drug for a cohort indication, without the reaction
    c = all other reports with the reaction
    d = all other reports without the reaction

The exposed group (a + b) is restricted to the cohort indication; the comparator is the rest
of FAERS. Because the exposed group is selected by indication, ratios are higher than in an
analysis that ignores indication.

Statistics: ROR and PRR (0.5 continuity correction) and EBGM with its 5th percentile (ebgm.py).
A pair is a candidate if a >= MIN_CASE_COUNT, the lower 95% bound of ROR exceeds
ROR_LOWER_CI_THRESHOLD and EBGM05 exceeds EBGM05_THRESHOLD (config.py).

    python3 -m signal_agent.stage1_signal_detection.disproportionality --cohort MYELOMA
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from .. import config, db
from ..stage0_preprocessing import event_ontology, faers_dedup
from . import ebgm as ebgm_mod


@dataclass
class CandidateSignal:
    drug: str
    drug_class: str
    reaction: str
    cohort: str
    a: int  # drug (in-cohort indication) + reaction
    b: int  # drug (in-cohort indication), no reaction
    c: int  # reaction, background (whole FAERS)
    d: int  # neither (background)
    drug_total: int  # a + b: cohort/indication-restricted exposure
    drug_total_global: int  # channeling diagnostic only, any indication -- not a table cell
    reaction_total_background: int
    total_reports: int
    ror: float
    ror_lower_ci: float
    ror_upper_ci: float
    prr: float
    expected_count: float
    ebgm: float
    ebgm05: float
    meddra_soc: str | None
    meddra_hlt: str | None


def _log(message: str = "") -> None:
    print(message, file=sys.stderr, flush=True)


def build_cohort_exposure_view(con, cohort: config.Cohort) -> None:
    """cohort_drug_exposure(report_id, canonical_drug): one row per
    report/drug where the drug matches a cohort TARGET drug AND was
    reported with a cohort indication on that same drug line."""

    db.drop_temp_object(con, "cohort_drug_exposure")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cohort_drug_exposure AS
        {cohort_exposure_select_sql(cohort)}
        """
    )


def cohort_exposure_select_sql(cohort: config.Cohort, source_table: str = "faers_event_drugs") -> str:
    """SELECT for cohort_drug_exposure, shared with
    stage0_preprocessing/cohort_db.py so both define the cohort identically."""
    parts = []
    for drug in cohort.drugs:
        name_pred = db.drug_name_predicate("medicinalproduct", drug)
        indication_pred = db.cohort_indication_predicate("drugindication", cohort)
        parts.append(
            f"""
            SELECT report_id, {db.sql_literal(drug.canonical)} AS canonical_drug
            FROM {source_table}
            WHERE {name_pred}
              AND drugindication IS NOT NULL
              AND {indication_pred}
            """
        )

    union_sql = "\nUNION ALL\n".join(parts)

    # Materialized as a TABLE, not a VIEW, by both callers: a VIEW would
    # re-scan core.event_drugs on every reference.
    return f"SELECT DISTINCT report_id, canonical_drug FROM ({union_sql})"


def global_drug_totals(con, cohort: config.Cohort) -> dict[str, int]:
    """Reports per target drug in all of FAERS, for any indication. Logged to show how much of each
    drug's use falls within the cohort indication; not used in the 2x2 table.
    """
    totals: dict[str, int] = {}
    for drug in cohort.drugs:
        name_pred = db.drug_name_predicate("medicinalproduct", drug)
        n = con.execute(
            f"SELECT COUNT(DISTINCT report_id) FROM faers_event_drugs WHERE {name_pred}"
        ).fetchone()[0]
        totals[drug.canonical] = n
    return totals


def build_cohort_reactions_view(con, cohort: config.Cohort | None = None) -> None:
    """Excludes reaction PT strings that are indication/disease-status
    leakage or administrative noise, not genuine adverse events -- see
    stage0_preprocessing/event_ontology.py for why this is a short,
    targeted exclusion rather than a MedDRA SOC-level filter."""
    cohort = cohort or config.get_cohort()
    db.drop_temp_object(con, "cohort_reactions")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cohort_reactions AS
        {cohort_reactions_select_sql(cohort)}
        """
    )


def cohort_reactions_select_sql(cohort: config.Cohort, source_table: str = "faers_event_reactions") -> str:
    """SELECT for cohort_reactions, shared with stage0_preprocessing/cohort_db.py."""
    excluded = event_ontology.excluded_reaction_terms(cohort)
    excluded_sql = ", ".join(db.sql_literal(t) for t in sorted(excluded))
    return f"""
        SELECT DISTINCT
            report_id,
            UPPER(TRIM(reactionmeddrapt)) AS reaction
        FROM {source_table}
        WHERE reactionmeddrapt IS NOT NULL
          AND TRIM(reactionmeddrapt) <> ''
          AND UPPER(TRIM(reactionmeddrapt)) NOT IN ({excluded_sql})
        """


def build_gps_fit_table(
    con, cohort: config.Cohort, cohort_totals: dict[str, int], total_reports: int
) -> tuple[np.ndarray, np.ndarray]:
    """Grid for fitting GPS: every cohort target drug against every reaction in the cohort
    vocabulary, including pairs with no reports.

    Fitting only on pairs with a >= MIN_CASE_COUNT leaves no background population and the
    optimizer converges to a degenerate solution. The grid covers the cohort's drugs, not every
    drug in FAERS.
    """

    _log("Building zero-inclusive drug x reaction grid for GPS fitting...")

    grid = con.execute(
        """
        WITH drugs AS (
            SELECT DISTINCT canonical_drug FROM cohort_drug_exposure
        ),
        reactions AS (
            SELECT reaction, COUNT(DISTINCT report_id) AS reaction_total
            FROM cohort_reactions
            GROUP BY 1
        ),
        observed AS (
            SELECT e.canonical_drug AS drug, r.reaction AS reaction,
                   COUNT(DISTINCT e.report_id) AS a
            FROM cohort_drug_exposure e
            JOIN cohort_reactions r ON r.report_id = e.report_id
            GROUP BY 1, 2
        )
        SELECT d.canonical_drug AS drug, r.reaction_total AS reaction_total,
               COALESCE(o.a, 0) AS a
        FROM drugs d
        CROSS JOIN reactions r
        LEFT JOIN observed o ON o.drug = d.canonical_drug AND o.reaction = r.reaction
        """
    ).fetchall()

    n_list = []
    e_list = []
    for drug, reaction_total, a in grid:
        drug_total = cohort_totals.get(drug, 0)
        expected = (drug_total * reaction_total) / total_reports if total_reports else 0.0
        n_list.append(a)
        e_list.append(max(expected, 1e-6))

    _log(f"  {len(n_list):,} drug x reaction pairs in the GPS-fitting grid (zero-inclusive)")
    return np.array(n_list, dtype=float), np.array(e_list, dtype=float)


def compute_ror_prr(a: int, b: int, c: int, d: int) -> tuple[float, float, float, float]:
    """Haldane-Anscombe corrected ROR, its 95% CI, and PRR."""
    ac, bc, cc, dc = a + 0.5, b + 0.5, c + 0.5, d + 0.5

    ror = (ac * dc) / (bc * cc)
    se_log_ror = math.sqrt(1 / ac + 1 / bc + 1 / cc + 1 / dc)
    ror_lower = math.exp(math.log(ror) - config.CI_Z * se_log_ror)
    ror_upper = math.exp(math.log(ror) + config.CI_Z * se_log_ror)

    prr = (ac / (ac + bc)) / (cc / (cc + dc))

    return ror, ror_lower, ror_upper, prr


# Public name used by stage2_agent/tools.py.
compute_ci_stats = compute_ror_prr


def generate_candidate_signals(con, cohort: config.Cohort | None = None) -> list[CandidateSignal]:
    cohort = cohort or config.get_cohort()

    _log(f"Cohort: {cohort.name}")
    # Every count below reads faers_event_* -- core.event_* minus duplicate
    # reports of the same case when config.DEDUPLICATE_REPORTS is on -- so
    # a, b, c and d all come from the same case universe.
    _log(f"FAERS de-duplication: {'ON' if config.DEDUPLICATE_REPORTS else 'OFF (raw reports)'}")
    faers_dedup.attach(con)
    _log("Building cohort exposure view (target drugs x cohort indication)...")
    build_cohort_exposure_view(con, cohort)

    _log("Building cohort reactions view (excluding indication/administrative noise)...")
    build_cohort_reactions_view(con, cohort)

    _log("Building MedDRA SOC/HLT lookup...")
    event_ontology.build_event_soc_lookup(con)

    _log("Computing per-drug cohort totals...")
    cohort_totals = dict(
        con.execute(
            "SELECT canonical_drug, COUNT(DISTINCT report_id) "
            "FROM cohort_drug_exposure GROUP BY 1"
        ).fetchall()
    )

    _log("Computing per-drug GLOBAL totals (channeling diagnostic only)...")
    drug_totals_global = global_drug_totals(con, cohort)

    for drug in cohort.drugs:
        c_n = cohort_totals.get(drug.canonical, 0)
        g_n = drug_totals_global.get(drug.canonical, 0)
        _log(f"  {drug.canonical:<28} {c_n:,} cohort reports / {g_n:,} global reports")

    _log(f"Computing drug x reaction co-occurrence (a >= {config.MIN_CASE_COUNT})...")
    co_occurrence = con.execute(
        """
        SELECT
            e.canonical_drug AS drug,
            r.reaction AS reaction,
            COUNT(DISTINCT e.report_id) AS a
        FROM cohort_drug_exposure e
        JOIN cohort_reactions r USING (report_id)
        GROUP BY 1, 2
        HAVING COUNT(DISTINCT e.report_id) >= ?
        """,
        [config.MIN_CASE_COUNT],
    ).fetchall()

    _log(f"  {len(co_occurrence):,} drug x reaction pairs meet the minimum count")

    reactions_seen = sorted({reaction for _, reaction, _ in co_occurrence})

    _log("Computing background reaction totals (whole FAERS database)...")
    reaction_totals: dict[str, int] = {}
    if reactions_seen:
        placeholders = ", ".join(db.sql_literal(r) for r in reactions_seen)
        reaction_totals = dict(
            con.execute(
                f"""
                SELECT
                    UPPER(TRIM(reactionmeddrapt)) AS reaction,
                    COUNT(DISTINCT report_id) AS reaction_total
                FROM faers_event_reactions
                WHERE UPPER(TRIM(reactionmeddrapt)) IN ({placeholders})
                GROUP BY 1
                """
            ).fetchall()
        )

    _log("Computing background report total (whole FAERS database)...")
    total_reports = con.execute(
        "SELECT COUNT(DISTINCT report_id) FROM faers_event_reports"
    ).fetchone()[0]

    drug_class_by_name = {d.canonical: d.drug_class for d in cohort.drugs}

    soc_lookup: dict[str, tuple[str | None, str | None]] = {
        reaction: (soc, hlt)
        for reaction, soc, hlt in con.execute(
            "SELECT reaction, soc_name, hlt_name FROM event_soc_lookup"
        ).fetchall()
    }

    # ------------------------------------------------------------
    # Build the full 2x2 table per pair first (needed for both ROR/PRR and
    # the EBGM fit, which needs every pair's (N, E) at once).
    # ------------------------------------------------------------

    rows = []
    for drug, reaction, a in co_occurrence:
        drug_total = cohort_totals.get(drug, 0)  # a + b: same population as `a`
        drug_total_global = drug_totals_global.get(drug, 0)  # diagnostic only
        reaction_total = reaction_totals.get(reaction, 0)

        b = drug_total - a
        c = reaction_total - a
        d = total_reports - a - b - c

        if b < 0 or c < 0 or d < 0:
            # Data inconsistency guard; should not happen given the queries
            # above, but never silently emit a nonsensical contingency table.
            continue

        expected = (drug_total * reaction_total) / total_reports if total_reports else 0.0

        rows.append(
            {
                "drug": drug,
                "reaction": reaction,
                "a": a,
                "b": b,
                "c": c,
                "d": d,
                "drug_total": drug_total,
                "drug_total_global": drug_total_global,
                "reaction_total": reaction_total,
                "expected": expected,
            }
        )

    if not rows:
        return []

    n_arr = np.array([r["a"] for r in rows], dtype=float)
    e_arr = np.array([max(r["expected"], 1e-6) for r in rows], dtype=float)

    # GPS is fitted on a separate zero-inclusive grid (build_gps_fit_table), not on `rows`,
    # which only holds pairs with a >= MIN_CASE_COUNT. The grid is not truncated, so
    # min_count=None.
    fit_n, fit_e = build_gps_fit_table(con, cohort, cohort_totals, total_reports)
    n_per_e = fit_n / fit_e
    _log(
        f"  N/E distribution over the fitting grid: "
        f"median={np.median(n_per_e):.3f} "
        f"IQR=[{np.percentile(n_per_e, 25):.3f}, {np.percentile(n_per_e, 75):.3f}]"
    )

    _log(f"Fitting GPS (EBGM) on {len(fit_n):,} zero-inclusive pairs...")
    gps_params = ebgm_mod.fit_gps(fit_n, fit_e, min_count=None)
    _log(
        f"  GPS fit: alpha1={gps_params['alpha1']:.3f} beta1={gps_params['beta1']:.3f} "
        f"alpha2={gps_params['alpha2']:.3f} beta2={gps_params['beta2']:.3f} "
        f"pi={gps_params['pi']:.3f} converged={gps_params['converged']}"
    )

    ebgm_values = ebgm_mod.ebgm(n_arr, e_arr, gps_params)
    ebgm05_values = ebgm_mod.ebgm_lower_bound(n_arr, e_arr, gps_params, quantile=0.05)

    candidates: list[CandidateSignal] = []

    for row, ebgm_val, ebgm05_val in zip(rows, ebgm_values, ebgm05_values):
        ror, ror_lower, ror_upper, prr = compute_ror_prr(row["a"], row["b"], row["c"], row["d"])

        if ror_lower <= config.ROR_LOWER_CI_THRESHOLD:
            continue
        if ebgm05_val <= config.EBGM05_THRESHOLD:
            continue

        soc_name, hlt_name = soc_lookup.get(row["reaction"], (None, None))

        candidates.append(
            CandidateSignal(
                drug=row["drug"],
                drug_class=drug_class_by_name[row["drug"]],
                reaction=row["reaction"],
                cohort=cohort.name,
                a=row["a"],
                b=row["b"],
                c=row["c"],
                d=row["d"],
                drug_total=row["drug_total"],
                drug_total_global=row["drug_total_global"],
                reaction_total_background=row["reaction_total"],
                total_reports=total_reports,
                ror=ror,
                ror_lower_ci=ror_lower,
                ror_upper_ci=ror_upper,
                prr=prr,
                expected_count=row["expected"],
                ebgm=float(ebgm_val),
                ebgm05=float(ebgm05_val),
                meddra_soc=soc_name,
                meddra_hlt=hlt_name,
            )
        )

    candidates.sort(key=lambda s: s.ebgm05, reverse=True)
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", default=None, help="Cohort name (default: config.ACTIVE_COHORT_NAME)")
    args = parser.parse_args()

    started = time.time()

    cohort = config.get_cohort(args.cohort)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    con = db.connect(read_only=True)
    try:
        candidates = generate_candidate_signals(con, cohort)
    finally:
        con.close()

    out_path = config.OUTPUT_DIR / f"candidate_signals_{cohort.name.lower()}_all{config.dedup_suffix()}.json"
    out_path.write_text(json.dumps([asdict(c) for c in candidates], indent=2))

    _log("")
    _log("=" * 80)
    _log("STAGE 1 COMPLETE")
    _log("=" * 80)
    _log(f"Cohort                    : {cohort.name}")
    _log(f"Target drugs              : {[d.canonical for d in cohort.drugs]}")
    _log(f"Candidates passing filter : {len(candidates):,}")
    _log(f"Written to                : {out_path}")
    _log(f"Elapsed                   : {time.time() - started:.1f}s")
    _log("")
    _log(f"{'DRUG':<24} {'REACTION':<35} {'A':>6} {'ROR_LO':>8} {'EBGM':>8} {'EBGM05':>8}")
    for c in candidates[:25]:
        _log(
            f"{c.drug:<24} {c.reaction[:35]:<35} {c.a:>6} "
            f"{c.ror_lower_ci:>8.2f} {c.ebgm:>8.2f} {c.ebgm05:>8.2f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
