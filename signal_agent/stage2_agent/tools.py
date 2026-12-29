#!/usr/bin/env python3
"""The six Stage 2 evidence tools, in SQL and Python.

known_safety_tool() searches the FDA label sections in config.AGENT_LABEL_COLUMNS.
"""

from __future__ import annotations

from typing import Any

from .. import config, db
from ..stage0_preprocessing import cohort_db
from ..stage1_signal_detection.disproportionality import compute_ci_stats
from .schemas import Signal


def _ensure_cohort_views(con, cohort: config.Cohort) -> None:
    """Idempotent: attaches the cohort database (stage0_preprocessing/
    cohort_db.py, built on first use) and exposes its tables as TEMP VIEWs;
    cohort_drug_exposure, cohort_reactions, cohort_event_drugs/_reactions/
    _reports/_patients, faers_totals, faers_reaction_totals; so any tool
    can be called standalone against a fresh connection. Keyed on the cohort
    name so switching cohorts mid-process re-attaches the right cohort.

    The tools query these cohort-only copies instead of core.event_*: every
    tool query is restricted to cohort reports anyway, so the results are
    identical, without re-scanning all of FAERS per signal."""
    exists = con.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = 'cohort_marker' LIMIT 1"
    ).fetchone()

    current = None
    if exists is not None:
        row = con.execute("SELECT cohort_name FROM cohort_marker").fetchone()
        current = row[0] if row else None

    if current == cohort.name:
        return

    cohort_db.attach(con, cohort)
    con.execute("CREATE OR REPLACE TEMP TABLE cohort_marker AS SELECT ? AS cohort_name", [cohort.name])


def _cohort_for(signal: Signal) -> config.Cohort:
    return config.get_cohort(signal.cohort)


# ============================================================
# Tool 1: temporal
# ============================================================

# Fewer case reports than this in either half of the trend comparison sets
# trend_details.low_count_warning (a descriptive rule, chosen in advance).
TREND_MIN_CASES = 5

# Years in which the drug has fewer cohort reports than this are excluded
# from persistence and trend (a case rate from a handful of reports is too
# unstable to count as a year of evidence). Excluded years are still listed
# in the output (excluded_years). A predefined descriptive rule.
TEMPORAL_MIN_DRUG_REPORTS_PER_YEAR = 20


def temporal_tool(con, signal: Signal) -> dict[str, Any]:
    _ensure_cohort_views(con, _cohort_for(signal))

    rows = con.execute(
        """
        WITH drug_years AS (
            SELECT report_id, report_year
            FROM cohort_event_drugs
            WHERE report_id IN (
                SELECT report_id FROM cohort_drug_exposure
                WHERE canonical_drug = ?
            )
        ),
        yearly_drug AS (
            SELECT report_year, COUNT(DISTINCT report_id) AS drug_reports
            FROM drug_years
            WHERE report_year IS NOT NULL
            GROUP BY 1
        ),
        yearly_case AS (
            SELECT dy.report_year, COUNT(DISTINCT dy.report_id) AS case_reports
            FROM drug_years dy
            JOIN cohort_reactions r ON r.report_id = dy.report_id
            WHERE r.reaction = ?
              AND dy.report_year IS NOT NULL
            GROUP BY 1
        )
        SELECT
            yd.report_year,
            yd.drug_reports,
            COALESCE(yc.case_reports, 0) AS case_reports
        FROM yearly_drug yd
        LEFT JOIN yearly_case yc USING (report_year)
        ORDER BY yd.report_year
        """,
        [signal.drug, signal.reaction],
    ).fetchall()

    all_years = [
        {
            "year": year,
            "drug_reports": drug_reports,
            "case_reports": case_reports,
            "case_rate": (case_reports / drug_reports) if drug_reports else 0.0,
        }
        for year, drug_reports, case_reports in rows
    ]
    # Persistence and trend use only years with enough drug reports.
    by_year = [y for y in all_years if y["drug_reports"] >= TEMPORAL_MIN_DRUG_REPORTS_PER_YEAR]
    excluded_years = [y for y in all_years if y["drug_reports"] < TEMPORAL_MIN_DRUG_REPORTS_PER_YEAR]

    years_with_cases = [y for y in by_year if y["case_reports"] > 0]
    years_with_drug = [y for y in by_year if y["drug_reports"] > 0]

    # persistence_fraction = years with the event / eligible years with the
    # drug. None (not 0.0) when there is no eligible year -- nothing was
    # measured, which must not look like measured zero persistence.
    if years_with_drug:
        persistence_fraction = len(years_with_cases) / len(years_with_drug)
    else:
        persistence_fraction = None

    # Trend: earlier vs. later half of the eligible years, compared on
    # EXPOSURE-WEIGHTED reporting proportions (total case reports / total drug
    # reports in each half), so a year with 5 drug reports doesn't count as
    # much as a year with 5,000.
    #   early rate 0, late > 0  -> NO_BASELINE (ratio undefined, not called
    #                              an ordinary increase)
    #   both rates 0            -> NO_CASES
    #   late > 1.5 x early      -> INCREASING
    #   late < 0.67 x early     -> DECREASING
    #   otherwise               -> STABLE
    # 1.5 / 0.67 are predefined descriptive cut-offs, not statistically
    # validated trend thresholds, and there is no significance test:
    # low_count_warning flags a comparison resting on fewer than
    # TREND_MIN_CASES case reports in either half. These are FAERS reporting
    # proportions, not incidence: a trend here does not by itself mean the
    # drug's clinical risk changed.
    trend = "INSUFFICIENT_DATA"
    trend_details = None
    if len(by_year) >= 4:
        half = len(by_year) // 2
        early, late = by_year[:half], by_year[half:]
        early_cases = sum(y["case_reports"] for y in early)
        late_cases = sum(y["case_reports"] for y in late)
        early_drug = sum(y["drug_reports"] for y in early)
        late_drug = sum(y["drug_reports"] for y in late)
        early_rate = early_cases / early_drug if early_drug else 0.0
        late_rate = late_cases / late_drug if late_drug else 0.0

        if early_rate == 0:
            trend = "NO_BASELINE" if late_rate > 0 else "NO_CASES"
        elif late_rate > early_rate * 1.5:
            trend = "INCREASING"
        elif late_rate < early_rate * 0.67:
            trend = "DECREASING"
        else:
            trend = "STABLE"

        trend_details = {
            "early_period": [early[0]["year"], early[-1]["year"]],
            "late_period": [late[0]["year"], late[-1]["year"]],
            "early_case_rate": round(early_rate, 4),
            "late_case_rate": round(late_rate, 4),
            # late / early; None when early_rate is 0 (ratio undefined)
            "rate_ratio": (round(late_rate / early_rate, 3) if early_rate else None),
            "early_case_reports": early_cases,
            "late_case_reports": late_cases,
            "early_drug_reports": early_drug,
            "late_drug_reports": late_drug,
            # descriptive flag, not a significance test
            "low_count_warning": early_cases < TREND_MIN_CASES or late_cases < TREND_MIN_CASES,
        }

    # by_year (and so every count/total above) covers only ELIGIBLE years: a
    # non-missing report_year with >= TEMPORAL_MIN_DRUG_REPORTS_PER_YEAR
    # drug reports. Years below that are listed in excluded_years.
    return {
        "min_drug_reports_per_year": TEMPORAL_MIN_DRUG_REPORTS_PER_YEAR,
        "persistence_fraction": (round(persistence_fraction, 3) if persistence_fraction is not None else None),
        "data_status": ["NO_DATA"] if persistence_fraction is None else ["OK"],
        "years_with_drug": len(years_with_drug),
        "years_with_event": len(years_with_cases),
        "total_drug_reports": sum(y["drug_reports"] for y in by_year),
        "total_case_reports": sum(y["case_reports"] for y in by_year),
        "trend": trend,
        "trend_details": trend_details,
        "by_year": by_year,
        "excluded_years": excluded_years,
    }


# ============================================================
# Tool 2: drug class consistency
# ============================================================

def drug_class_tool(con, signal: Signal) -> dict[str, Any]:
    """Do the other target drugs of the same class (cohort.classmates: same
    drug_class in config.py) show the same reaction signal?

    A classmate "supports" the signal when a >= config.MIN_CASE_COUNT AND
    ror_lower > config.ROR_LOWER_CI_THRESHOLD -- deliberately NOT Stage 1's
    full filter (which also requires EBGM05 > config.EBGM05_THRESHOLD).
    Refitting GPS per classmate per signal is impractical to do at
    investigation time; this is a documented, deliberate difference from
    Stage 1's screening criterion, not an oversight.

    evidence_status per classmate:
      SUPPORTED             meets the criteria above
      NOT_SUPPORTED         criteria not met although the classmate was
                            expected to be able to meet the case-count part
      LOW_EXPECTED_SUPPORT  fewer than MIN_CASE_COUNT cases AND fewer than
                            MIN_CASE_COUNT expected even if it had the target
                            drug's reporting proportion (expected =
                            drug_reports x target proportion). A HEURISTIC:
                            it assumes the classmate shares the target's
                            proportion and is not a formal test of whether
                            there is enough evidence (not a power analysis).
      INSUFFICIENT_DATA     no cohort reports for the classmate, or its 2x2
                            table is invalid
    Summary numbers:
      n_evaluable        SUPPORTED + NOT_SUPPORTED classmates
      support_fraction   n_supporting / n_evaluable (None if none evaluable).
                         1.0 can mean 1 of 1 or 5 of 5 -- read it with the
                         counts.
      classmate_coverage n_evaluable / n_classmates: how much of the class
                         could be evaluated at all (None if no classmates).
    data_status NO_CLASSMATE_DATA when no classmate is evaluable.

    A classmate with 0 cases gets ror / ror_lower_ci / ror_upper_ci = None
    (the zero-cell correction would otherwise show a positive ROR that
    reflects no observed case).

    Each ROR compares the drug against ALL FAERS reports (the same
    background as Stage 1), not against the other classmates. So differences
    between classmates are descriptive, not tested: NOT_SUPPORTED means the
    classmate did not meet the criteria, NOT that its risk is demonstrably
    different from the target drug's."""
    cohort = _cohort_for(signal)
    _ensure_cohort_views(con, cohort)

    classmates = cohort.classmates(signal.drug)

    # FAERS-wide background for the 2x2 table, precomputed once per cohort database.
    total_reports = con.execute("SELECT total_reports FROM faers_totals").fetchone()[0]

    row = con.execute(
        "SELECT n_reports FROM faers_reaction_totals WHERE reaction = ?",
        [signal.reaction],
    ).fetchone()
    reaction_total = row[0] if row else 0

    def exposure_and_cases(canonical: str) -> tuple[int, int]:
        drug_total = con.execute(
            "SELECT COUNT(DISTINCT report_id) FROM cohort_drug_exposure "
            "WHERE canonical_drug = ?",
            [canonical],
        ).fetchone()[0]
        a = con.execute(
            """
            SELECT COUNT(DISTINCT e.report_id)
            FROM cohort_drug_exposure e
            JOIN cohort_reactions r ON r.report_id = e.report_id
            WHERE e.canonical_drug = ? AND r.reaction = ?
            """,
            [canonical, signal.reaction],
        ).fetchone()[0]
        return drug_total, a

    target_drug_reports, target_cases = exposure_and_cases(signal.drug)
    target_proportion = target_cases / target_drug_reports if target_drug_reports else None

    classmate_results = []
    supporting = 0
    not_supporting = 0

    for classmate in classmates:
        drug_total, a = exposure_and_cases(classmate.canonical)
        result: dict[str, Any] = {
            "drug": classmate.canonical,
            "drug_reports": drug_total,
            "case_count": a,
        }

        if drug_total == 0:
            result |= {"evidence_status": "INSUFFICIENT_DATA", "note": "not observed in cohort"}
            classmate_results.append(result)
            continue

        expected = drug_total * target_proportion if target_proportion is not None else None
        result["reporting_proportion"] = round(a / drug_total, 5)
        result["expected_cases_at_target_proportion"] = (round(expected, 2) if expected is not None else None)

        b = drug_total - a
        c = reaction_total - a
        d = total_reports - a - b - c
        if b < 0 or c < 0 or d < 0:
            result |= {"evidence_status": "INSUFFICIENT_DATA", "note": "contingency table invalid"}
            classmate_results.append(result)
            continue

        if a == 0:
            # No observed case: compute_ci_stats' zero-cell correction would
            # still produce a positive ROR, which is not an observed
            # disproportionality -- report none.
            supports = False
            result |= {"ror": None, "ror_lower_ci": None, "ror_upper_ci": None, "supports_signal": False}
        else:
            ror, ror_lower, ror_upper, prr = compute_ci_stats(a, b, c, d)
            supports = a >= config.MIN_CASE_COUNT and ror_lower > config.ROR_LOWER_CI_THRESHOLD
            result |= {
                "ror": round(ror, 3),
                "ror_lower_ci": round(ror_lower, 3),
                "ror_upper_ci": round(ror_upper, 3),
                "supports_signal": supports,
            }

        if supports:
            status = "SUPPORTED"
            supporting += 1
        elif a < config.MIN_CASE_COUNT and expected is not None and expected < config.MIN_CASE_COUNT:
            # heuristic, see docstring
            status = "LOW_EXPECTED_SUPPORT"
            result["note"] = (
                f"expected < {config.MIN_CASE_COUNT} cases even at the target drug's reporting proportion"
            )
        else:
            status = "NOT_SUPPORTED"
            not_supporting += 1
        result["evidence_status"] = status
        classmate_results.append(result)

    n_evaluable = supporting + not_supporting
    classmate_coverage = n_evaluable / len(classmates) if classmates else None

    return {
        "target_drug": signal.drug,
        "drug_class": signal.drug_class,
        # every target drug of this class in the cohort definition (config.py)
        "class_members": [signal.drug] + [c.canonical for c in classmates],
        "target": {
            "drug_reports": target_drug_reports,
            "case_count": target_cases,
            "reporting_proportion": (round(target_proportion, 5) if target_proportion is not None else None),
            "ror": round(signal.ror, 3),
            "ror_lower_ci": round(signal.ror_lower_ci, 3),
            "ror_upper_ci": round(signal.ror_upper_ci, 3),
        },
        "classmates": classmate_results,
        "n_classmates": len(classmates),
        "n_evaluable": n_evaluable,
        "n_supporting": supporting,
        "n_low_expected_support": sum(
            1 for r in classmate_results if r["evidence_status"] == "LOW_EXPECTED_SUPPORT"
        ),
        "n_insufficient_data": sum(
            1 for r in classmate_results if r["evidence_status"] == "INSUFFICIENT_DATA"
        ),
        "support_fraction": (round(supporting / n_evaluable, 3) if n_evaluable else None),
        "classmate_coverage": (round(classmate_coverage, 3) if classmate_coverage is not None else None),
        "data_status": ["NO_CLASSMATE_DATA"] if n_evaluable == 0 else ["OK"],
    }


# ============================================================
# Tool 3: advanced-disease documentation
#
# Compares how often advanced disease (refractory / recurrent / progression)
# is EXPLICITLY documented in the indication text of the drug-event case
# reports vs. the drug's non-case reports, with status coverage alongside.
# It measures documentation, not how advanced the patients are: most FAERS
# reports carry no disease status. Only meaningful for cohorts with a
# populated disease_status_map (myeloma); cohorts without one report
# NO_DISEASE_STATUS_DATA rather than a fabricated result.
# ============================================================

_ADVANCED_STATUSES = {"REFRACTORY", "RECURRENT", "PROGRESSION"}
# Statuses that say the disease is NOT advanced. ACTIVE_UNSPECIFIED ("...
# without mention of remission") is active disease with no information on
# refractory/relapsed, so it is NOT counted as known non-advanced.
_KNOWN_NON_ADVANCED_STATUSES = {"REMISSION"}
# Fewer advanced-coded case reports than this sets low_count_warning
# (a descriptive rule, chosen in advance).
DISEASE_CONTEXT_MIN_ADVANCED_CASES = 5

# Precedence for collapsing a report to ONE status when its event_drugs rows
# carry multiple distinct drugindication strings that map to different
# statuses (e.g. one line says "MULTIPLE MYELOMA", another on the same
# report says "PLASMA CELL MYELOMA REFRACTORY") -- without this, counting
# DISTINCT (report_id, indication) pairs double-counts that single report
# across two status buckets and inflates the breakdown totals. Advanced
# statuses take precedence (a report that is EVER coded refractory/
# recurrent/progressing is "advanced" for this tool's purpose, regardless
# of what else it's also coded as); order among non-advanced statuses is
# arbitrary since only advanced vs. known non-advanced vs. unknown matters.
_STATUS_PRECEDENCE = ("PROGRESSION", "REFRACTORY", "RECURRENT", "REMISSION", "ACTIVE_UNSPECIFIED", "UNSPECIFIED")


def _collapse_to_one_status_per_report(cohort: config.Cohort, rows: list[tuple]) -> dict[str, int]:
    best_status: dict[str, str] = {}
    for report_id, indication in rows:
        status = cohort.disease_status(indication)
        current = best_status.get(report_id)
        if current is None or _STATUS_PRECEDENCE.index(status) < _STATUS_PRECEDENCE.index(current):
            best_status[report_id] = status

    counts: dict[str, int] = {}
    for status in best_status.values():
        counts[status] = counts.get(status, 0) + 1
    return counts


def disease_context_tool(con, signal: Signal) -> dict[str, Any]:
    """Is advanced disease (refractory / recurrent / progression) DOCUMENTED
    more often on the drug-event case reports than on the drug's other
    reports? Numbers only

    Population: reports of this drug with a cohort indication (the same
    reports as cohort_drug_exposure). Each report gets one disease status
    (_STATUS_PRECEDENCE).
      cases     = those with the reaction
      non-cases = those without it (the cases are NOT part of the comparator)

    Per group: advanced documentation rate = reports explicitly coded
    advanced / all reports in the group (UNSPECIFIED stays in the
    denominator).
      advanced_status_documentation_ratio      = case rate / non-case rate
      advanced_status_documentation_difference = case rate - non-case rate
                                                 (bounded -1..1)
    These measure how often advanced disease is DOCUMENTED, not how common
    it is: in myeloma 77-98% of reports carry no disease status, and
    coverage differs between groups. A positive difference does not show
    that patients with the event have more advanced disease.

    Coverage per group = reports with a known status (advanced or
    REMISSION) / all reports in the group. ACTIVE_UNSPECIFIED ("without
    mention of remission") is NOT known non-advanced. The known-status rates
    and rate_ratio_known_status compare advanced vs. REMISSION among known
    statuses only -- closer to the clinical question, but REMISSION is rare,
    so they are often ~1 or undefined.

    Undefined values are None, never 0. data_status lists why:
      NO_DISEASE_STATUS_DATA  cohort has no disease_status_map
      NO_NONCASE_REPORTS      every report of the drug has the reaction
      NO_ADVANCED_NONCASES    non-case advanced rate is 0 -> ratio undefined
      NO_KNOWN_STATUS_CASES / NO_KNOWN_STATUS_NONCASES
                              no known status in that group -> known-status
                              rate (and ratio) undefined
    low_count_warning: fewer than DISEASE_CONTEXT_MIN_ADVANCED_CASES case
    reports coded advanced."""
    cohort = _cohort_for(signal)
    _ensure_cohort_views(con, cohort)

    if not cohort.disease_status_map:
        return {
            "data_status": ["NO_DISEASE_STATUS_DATA"],
            "note": f"cohort {cohort.name} has no disease_status_map configured",
        }

    drug = cohort.drug_by_name(signal.drug)
    name_pred = db.drug_name_predicate("medicinalproduct", drug)
    indication_pred = db.cohort_indication_predicate("drugindication", cohort)

    def status_breakdown(reaction_filter_sql: str, params: list) -> dict[str, int]:
        rows = con.execute(
            f"""
            SELECT DISTINCT report_id, UPPER(TRIM(drugindication)) AS indication
            FROM cohort_event_drugs
            WHERE {name_pred}
              AND drugindication IS NOT NULL
              AND {indication_pred}
              {reaction_filter_sql}
            """,
            params,
        ).fetchall()
        # One status per report_id, not one per (report_id, indication) pair.
        return _collapse_to_one_status_per_report(cohort, rows)

    case_breakdown = status_breakdown(
        "AND report_id IN (SELECT report_id FROM cohort_reactions WHERE reaction = ?)",
        [signal.reaction],
    )
    all_breakdown = status_breakdown("", [])
    # A report's status comes from its own indication rows, so it is the same
    # in both queries: non-cases = all reports minus case reports, per status.
    noncase_breakdown = {
        st: all_breakdown.get(st, 0) - case_breakdown.get(st, 0)
        for st in all_breakdown
        if all_breakdown.get(st, 0) - case_breakdown.get(st, 0) > 0
    }

    def summarize(breakdown: dict[str, int]) -> dict[str, Any]:
        total = sum(breakdown.values())
        advanced = sum(n for st, n in breakdown.items() if st in _ADVANCED_STATUSES)
        known = advanced + sum(n for st, n in breakdown.items() if st in _KNOWN_NON_ADVANCED_STATUSES)
        return {
            "reports": total,
            "advanced": advanced,
            "known": known,
            "rate": (advanced / total if total else None),
            "coverage": (known / total if total else None),
            "rate_known": (advanced / known if known else None),
        }

    case, non = summarize(case_breakdown), summarize(noncase_breakdown)

    def r4(x):
        return round(x, 4) if x is not None else None

    def ratio(x, y):
        return round(x / y, 3) if (x is not None and y) else None

    data_status = []
    if non["reports"] == 0:
        data_status.append("NO_NONCASE_REPORTS")
    elif non["advanced"] == 0:
        data_status.append("NO_ADVANCED_NONCASES")
    if case["known"] == 0:
        data_status.append("NO_KNOWN_STATUS_CASES")
    if non["known"] == 0:
        data_status.append("NO_KNOWN_STATUS_NONCASES")

    return {
        "case_disease_status_breakdown": case_breakdown,
        "noncase_disease_status_breakdown": noncase_breakdown,
        "case_reports": case["reports"],
        "noncase_reports": non["reports"],
        "case_advanced_count": case["advanced"],
        "noncase_advanced_count": non["advanced"],
        "case_advanced_documentation_rate": r4(case["rate"]),
        "noncase_advanced_documentation_rate": r4(non["rate"]),
        "advanced_status_documentation_ratio": ratio(case["rate"], non["rate"]),
        "advanced_status_documentation_difference": (
            r4(case["rate"] - non["rate"]) if case["rate"] is not None and non["rate"] is not None else None
        ),
        "case_reports_with_known_status": case["known"],
        "noncase_reports_with_known_status": non["known"],
        "case_status_coverage": r4(case["coverage"]),
        "noncase_status_coverage": r4(non["coverage"]),
        "case_advanced_rate_known_status": r4(case["rate_known"]),
        "noncase_advanced_rate_known_status": r4(non["rate_known"]),
        "rate_ratio_known_status": ratio(case["rate_known"], non["rate_known"]),
        "low_count_warning": case["advanced"] < DISEASE_CONTEXT_MIN_ADVANCED_CASES,
        "data_status": data_status or ["OK"],
    }


# ============================================================
# Tool 4: co-medication dependency
# ============================================================

# Co-drugs listed per signal: the most frequent among the case reports.
COMEDICATION_TOP_N = 10
# Fewer case or non-case reports than this listing a co-drug sets that
# co-drug's low_count_warning (a descriptive rule, chosen in advance).
COMEDICATION_MIN_COUNT = 5

# (cohort, target drug, cohort-database mtime) -> {co_drug: number of the
# drug's cohort reports that also list it}. Reaction-independent, so
# computed once per process; the mtime in the key means a rebuilt cohort
# database is never served stale counts.
_CO_DRUG_TOTALS_CACHE: dict[tuple[str, str, int], dict[str, int]] = {}
# Same key -> number of the drug's cohort reports listing ANY other drug.
_ANY_CO_DRUG_TOTALS_CACHE: dict[tuple[str, str, int], int] = {}


def _reports_with_other_drug(con, cohort: config.Cohort, drug: "config.Drug", report_filter_sql: str) -> int:
    """Distinct reports of the drug (cohort_drug_exposure) matching
    report_filter_sql that list at least one OTHER drug (same exclusion of
    the target drug as _co_drug_counts)."""
    return con.execute(
        f"""
        SELECT COUNT(DISTINCT d.report_id)
        FROM cohort_event_drugs d
        WHERE d.report_id IN (
            SELECT report_id FROM cohort_drug_exposure WHERE canonical_drug = ?
        )
          {report_filter_sql}
          AND d.medicinalproduct IS NOT NULL
          AND NOT ({db.drug_name_predicate("medicinalproduct", drug)})
          AND ({_co_drug_case_expression(cohort)}) <> ?
        """,
        [drug.canonical, drug.canonical],
    ).fetchone()[0]


def _co_drug_case_expression(cohort: config.Cohort) -> str:
    """Canonicalize co-drug names against the cohort's OWN known drugs
    (target + background) before grouping -- otherwise raw UPPER(TRIM(...))
    grouping treats e.g. "DEXAMETHASONE" and "DEXAMETHASONE SODIUM
    PHOSPHATE" as separate co-drugs. Only catches variants covered by an
    existing Drug's name_patterns (not a general drug-name normalizer), so
    uncatalogued names still group by raw string. Done in SQL so
    COUNT(DISTINCT report_id) stays correct per canonical bucket."""
    known_drugs = cohort.drugs + cohort.background_drugs
    case_lines = [
        f"WHEN {' OR '.join(f'UPPER(TRIM(medicinalproduct)) LIKE {db.sql_literal(p.upper())}' for p in d.name_patterns)} "
        f"THEN {db.sql_literal(d.canonical)}"
        for d in known_drugs
    ]
    return "CASE " + " ".join(case_lines) + " ELSE UPPER(TRIM(medicinalproduct)) END"


def _co_drug_counts(con, cohort: config.Cohort, drug: "config.Drug", report_filter_sql: str) -> dict[str, int]:
    """{co_drug: distinct reports} among the target drug's cohort reports
    (cohort_drug_exposure) matching report_filter_sql. The target drug is
    excluded twice: by its name patterns before canonicalization and by its
    canonical name after it, so it can never appear as its own co-drug."""
    co_drug_case = _co_drug_case_expression(cohort)
    name_pred = db.drug_name_predicate("medicinalproduct", drug)
    rows = con.execute(
        f"""
        SELECT co_drug, COUNT(DISTINCT report_id) AS n FROM (
            SELECT d.report_id, {co_drug_case} AS co_drug
            FROM cohort_event_drugs d
            WHERE d.report_id IN (
                SELECT report_id FROM cohort_drug_exposure WHERE canonical_drug = ?
            )
              {report_filter_sql}
              AND d.medicinalproduct IS NOT NULL
              AND NOT ({name_pred})
        )
        WHERE co_drug <> ?
        GROUP BY 1
        """,
        [drug.canonical, drug.canonical],
    ).fetchall()
    return dict(rows)


def comedication_tool(con, signal: Signal) -> dict[str, Any]:
    """Which other drugs appear on the drug-event case reports, and are they
    more common there than on the same drug's other reports?

    Population: the target drug's cohort reports (cohort_drug_exposure).
      cases     = those with the reaction
      non-cases = those without it
    For each of the COMEDICATION_TOP_N most frequent co-drugs among cases:
      case_prevalence       = case reports listing it / case reports
      noncase_prevalence    = non-case reports listing it / non-case reports
      prevalence_difference = case - noncase prevalence (absolute enrichment)
      prevalence_ratio      = case / noncase prevalence (None when the
                              noncase prevalence is 0)
    A co-drug that is common among
    cases but equally common among non-cases is not enriched. These are
    reporting associations, not evidence that a co-drug caused or
    confounded the reaction. A report with no other drug recorded is absence
    of a RECORDED co-medication, not proof of monotherapy.

    Read the counts before the ratio: when the noncase prevalence is tiny,
    prevalence_ratio becomes huge (e.g. 31 of 31 cases vs 41 of 92,667
    non-cases -> ratio 2,260), so the exact case_count / noncase_count and
    prevalence_difference are more informative. low_count_warning marks a
    co-drug with fewer than COMEDICATION_MIN_COUNT case OR non-case reports.
    A co-drug on (nearly) every case report together with many other
    co-drugs can also mean the cases are repeated reports of one patient
    (FAERS is de-duplicated only by explicit case identifiers, so duplicates
    filed under unlinked numbers can remain) -- check before treating them
    as independent.

    Two different questions are answered:
      any_comedication_*  are case reports more likely to list ANY other
                          drug? (an overall indicator of recorded
                          polypharmacy; bounded difference -1..1)
      co_drugs            is a PARTICULAR drug more common among cases?
                          (the one relevant to co-medication confounding --
                          judge each co-drug on its own counts, the co-drugs
                          are not equally relevant clinically)"""
    cohort = _cohort_for(signal)
    _ensure_cohort_views(con, cohort)
    drug = cohort.drug_by_name(signal.drug)

    case_filter = (
        "AND d.report_id IN (SELECT report_id FROM cohort_reactions WHERE reaction = "
        + db.sql_literal(signal.reaction) + ")"
    )
    drug_reports = con.execute(
        "SELECT COUNT(DISTINCT report_id) FROM cohort_drug_exposure WHERE canonical_drug = ?",
        [signal.drug],
    ).fetchone()[0]
    case_total = con.execute(
        """
        SELECT COUNT(DISTINCT e.report_id)
        FROM cohort_drug_exposure e
        JOIN cohort_reactions r ON r.report_id = e.report_id
        WHERE e.canonical_drug = ? AND r.reaction = ?
        """,
        [signal.drug, signal.reaction],
    ).fetchone()[0]
    noncase_total = drug_reports - case_total

    if case_total == 0:
        return {
            "drug": signal.drug,
            "reaction": signal.reaction,
            "case_reports_total": 0,
            "noncase_reports_total": noncase_total,
            "co_drugs": [],
            "data_status": ["NO_DATA"],
        }

    case_counts = _co_drug_counts(con, cohort, drug, case_filter)
    key = (cohort.name, drug.canonical, cohort_db.cohort_db_path(cohort).stat().st_mtime_ns)
    if key not in _CO_DRUG_TOTALS_CACHE:
        _CO_DRUG_TOTALS_CACHE[key] = _co_drug_counts(con, cohort, drug, "")
    all_counts = _CO_DRUG_TOTALS_CACHE[key]

    case_with_other_drug = _reports_with_other_drug(con, cohort, drug, case_filter)
    if key not in _ANY_CO_DRUG_TOTALS_CACHE:
        _ANY_CO_DRUG_TOTALS_CACHE[key] = _reports_with_other_drug(con, cohort, drug, "")
    noncase_with_other_drug = _ANY_CO_DRUG_TOTALS_CACHE[key] - case_with_other_drug
    p_any_case = case_with_other_drug / case_total
    p_any_noncase = (noncase_with_other_drug / noncase_total) if noncase_total else None

    known_classes = {d.canonical: d.drug_class for d in cohort.drugs + cohort.background_drugs}
    # Most frequent among cases; ties broken by name so the list is stable.
    top = sorted(case_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:COMEDICATION_TOP_N]

    co_drugs = []
    for co_drug, n_case in top:
        n_noncase = all_counts.get(co_drug, 0) - n_case
        p_case = n_case / case_total
        p_noncase = (n_noncase / noncase_total) if noncase_total else None
        co_drugs.append(
            {
                "co_drug": co_drug,
                "drug_class": known_classes.get(co_drug),  # cohort catalogue only; None if unknown
                "case_count": n_case,
                "noncase_count": n_noncase,
                "case_prevalence": round(p_case, 4),
                "noncase_prevalence": (round(p_noncase, 4) if p_noncase is not None else None),
                "prevalence_difference": (round(p_case - p_noncase, 4) if p_noncase is not None else None),
                "prevalence_ratio": (round(p_case / p_noncase, 3) if p_noncase else None),
                "low_count_warning": n_case < COMEDICATION_MIN_COUNT or n_noncase < COMEDICATION_MIN_COUNT,
            }
        )

    return {
        "drug": signal.drug,
        "reaction": signal.reaction,
        "case_reports_total": case_total,
        "noncase_reports_total": noncase_total,
        # absence of a recorded co-medication, not proof of monotherapy
        "case_reports_with_no_other_drug_recorded": case_total - case_with_other_drug,
        "noncase_reports_with_no_other_drug_recorded": noncase_total - noncase_with_other_drug,
        "any_comedication_case_prevalence": round(p_any_case, 4),
        "any_comedication_noncase_prevalence": (round(p_any_noncase, 4) if p_any_noncase is not None else None),
        "any_comedication_prevalence_difference": (
            round(p_any_case - p_any_noncase, 4) if p_any_noncase is not None else None
        ),
        "co_drugs": co_drugs,
        "data_status": ["NO_NONCASE_REPORTS"] if noncase_total == 0 else ["OK"],
    }


# ============================================================
# Tool 5: patient / severity profile
# ============================================================

# FAERS patient_onset_age_unit code -> factor converting the age to years.
# A report with no unit (or an unknown code) is treated as age unknown.
_AGE_UNIT_TO_YEARS = {
    "800": 10.0,           # decade
    "801": 1.0,            # year
    "802": 1 / 12,         # month
    "803": 1 / 52.1775,    # week
    "804": 1 / 365.25,     # day
    "805": 1 / 8766.0,     # hour
}

# (cohort, target drug, cohort-database mtime) -> severity counts over ALL
# of the drug's cohort reports. Reaction-independent; used to get the
# non-case comparison (all reports minus case reports).
_SEVERITY_TOTALS_CACHE: dict[tuple[str, str, int], dict[str, int]] = {}


# A report's patient rows whose converted ages differ by more than this are
# treated as conflicting (age unknown).
SEVERITY_AGE_CONFLICT_YEARS = 1.0


def _severity_counts(con, canonical: str, reaction: str | None) -> dict[str, int]:
    """Report-level counts among the drug's cohort reports (restricted to
    those with `reaction` when given). One row per report: a few reports
    have duplicate rows in event_reports / event_patients, so outcome flags
    are combined per report (bool_or). Demographics are accepted only when
    consistent: sex only if all valid values on the report agree, age only
    if its converted ages are within SEVERITY_AGE_CONFLICT_YEARS (then
    averaged); otherwise unknown, and counted as a conflict."""
    age_years = "CASE " + " ".join(
        f"WHEN pat.patient_onset_age_unit = '{code}' THEN TRY_CAST(pat.patient_onset_age AS DOUBLE) * {factor!r}"
        for code, factor in _AGE_UNIT_TO_YEARS.items()
    ) + " END"
    reaction_filter = (
        "AND e.report_id IN (SELECT report_id FROM cohort_reactions WHERE reaction = ?)" if reaction else ""
    )
    params = [canonical] + ([reaction] if reaction else [])
    row = con.execute(
        f"""
        WITH reps AS (
            SELECT DISTINCT e.report_id
            FROM cohort_drug_exposure e
            WHERE e.canonical_drug = ? {reaction_filter}
        ),
        rep AS (
            SELECT r.report_id,
                   bool_or(r.serious = '1') AS serious,
                   bool_or(r.serious IS NOT NULL) AS serious_known,
                   bool_or(r.seriousnessdeath = '1') AS death,
                   bool_or(r.seriousnesshospitalization = '1') AS hosp
            FROM cohort_event_reports r
            WHERE r.report_id IN (SELECT report_id FROM reps)
            GROUP BY 1
        ),
        pat_raw AS (
            SELECT pat.report_id,
                   COUNT(DISTINCT pat.patient_sex) FILTER (WHERE pat.patient_sex IN ('1', '2')) AS n_sex,
                   max(pat.patient_sex) FILTER (WHERE pat.patient_sex IN ('1', '2')) AS any_sex,
                   min({age_years}) AS age_min,
                   max({age_years}) AS age_max,
                   avg({age_years}) AS age_avg
            FROM cohort_event_patients pat
            WHERE pat.report_id IN (SELECT report_id FROM reps)
            GROUP BY 1
        ),
        pat AS (
            SELECT report_id,
                   CASE WHEN n_sex = 1 THEN any_sex END AS sex,
                   CASE WHEN age_max - age_min <= {SEVERITY_AGE_CONFLICT_YEARS} THEN age_avg END AS age_years,
                   n_sex > 1 AS sex_conflict,
                   COALESCE(age_max - age_min > {SEVERITY_AGE_CONFLICT_YEARS}, false) AS age_conflict
            FROM pat_raw
        )
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE rep.serious),
            COUNT(*) FILTER (WHERE rep.serious_known),
            COUNT(*) FILTER (WHERE rep.death),
            COUNT(*) FILTER (WHERE rep.hosp),
            COUNT(*) FILTER (WHERE pat.sex = '1'),
            COUNT(*) FILTER (WHERE pat.sex = '2'),
            COUNT(*) FILTER (WHERE pat.age_years IS NOT NULL),
            COUNT(*) FILTER (WHERE pat.age_years >= 65),
            COUNT(*) FILTER (WHERE pat.sex_conflict),
            COUNT(*) FILTER (WHERE pat.age_conflict)
        FROM reps
        LEFT JOIN rep USING (report_id)
        LEFT JOIN pat USING (report_id)
        """,
        params,
    ).fetchone()
    keys = ("n", "serious", "serious_known", "death", "hosp", "male", "female", "age_known", "age_65_plus",
            "sex_conflict", "age_conflict")
    return dict(zip(keys, row))


def severity_tool(con, signal: Signal) -> dict[str, Any]:
    """Seriousness and demographics of the drug-event case reports, as counts
    and proportions.

    Outcome flags are REPORT-level: seriousnessdeath = '1' means death was
    recorded as a serious outcome of the report, not that this reaction
    caused the death (same for hospitalization). Outcomes are not mutually
    exclusive. Seriousness proportions use all case reports as the
    denominator (serious_flag_missing_count shows how many lack the flag);
    the same proportions for the drug's non-case reports (its cohort reports
    without the reaction) are given for context. Sex and age proportions use
    only reports where they are known; ages are converted to years from the
    FAERS age unit, and an age without a unit counts as unknown.

    severity_differences = case proportion - non-case proportion for each
    outcome (bounded -1..1; None when there are no non-case reports). They
    are differences in REPORT-LEVEL outcomes, not the severity attributable
    to this reaction. serious_flag_coverage = share of reports where the
    serious flag is present at all: an absent flag is missing information,
    not a reported non-serious outcome."""
    cohort = _cohort_for(signal)
    _ensure_cohort_views(con, cohort)

    case = _severity_counts(con, signal.drug, signal.reaction)
    n = case["n"]
    if n == 0:
        return {"case_reports_total": 0, "data_status": ["NO_DATA"]}

    key = (cohort.name, signal.drug, cohort_db.cohort_db_path(cohort).stat().st_mtime_ns)
    if key not in _SEVERITY_TOTALS_CACHE:
        _SEVERITY_TOTALS_CACHE[key] = _severity_counts(con, signal.drug, None)
    total = _SEVERITY_TOTALS_CACHE[key]
    non = {k: total[k] - case[k] for k in case}

    def prop(x, d):
        return round(x / d, 4) if d else None

    sex_known = case["male"] + case["female"]

    def diff(key):
        if not non["n"]:
            return None
        return round(case[key] / n - non[key] / non["n"], 4)

    return {
        "case_reports_total": n,
        "seriousness": {
            "serious_count": case["serious"],
            "serious_proportion": prop(case["serious"], n),
            "serious_flag_missing_count": n - case["serious_known"],
            "serious_flag_coverage": prop(case["serious_known"], n),
            "death_count": case["death"],
            "death_proportion": prop(case["death"], n),
            "hospitalization_count": case["hosp"],
            "hospitalization_proportion": prop(case["hosp"], n),
        },
        "noncase_seriousness": {
            "noncase_reports_total": non["n"],
            "serious_proportion": prop(non["serious"], non["n"]),
            "serious_flag_missing_count": non["n"] - non["serious_known"],
            "serious_flag_coverage": prop(non["serious_known"], non["n"]),
            "death_proportion": prop(non["death"], non["n"]),
            "hospitalization_proportion": prop(non["hosp"], non["n"]),
        },
        "severity_differences": {
            "serious_prevalence_difference": diff("serious"),
            "death_prevalence_difference": diff("death"),
            "hospitalization_prevalence_difference": diff("hosp"),
        },
        "demographics": {
            "male_count": case["male"],
            "female_count": case["female"],
            "sex_known_count": sex_known,
            "sex_coverage": prop(sex_known, n),
            "male_proportion": prop(case["male"], sex_known),
            "female_proportion": prop(case["female"], sex_known),
            "age_known_count": case["age_known"],
            "age_coverage": prop(case["age_known"], n),
            "age_65_plus_count": case["age_65_plus"],
            "age_65_plus_proportion": prop(case["age_65_plus"], case["age_known"]),
            "sex_conflict_count": case["sex_conflict"],
            "age_conflict_count": case["age_conflict"],
        },
        "data_status": ["NO_NONCASE_REPORTS"] if non["n"] == 0 else ["OK"],
    }


# ============================================================
# Tool 6: known-safety-information lookup
# ============================================================

# ---- terminology -----------------------------------------------------------

# MedDRA qualifier words appended to a base concept ("LYMPHOCYTE COUNT
# DECREASED", "...NEUROTOXICITY SYNDROME"). Removing one gives a BROADER
# phrase, which can only ever produce a RELATED match -- never an equivalent
# one ("LYMPHOCYTE COUNT" is not "LYMPHOCYTE COUNT DECREASED").
_MEDDRA_QUALIFIER_SUFFIXES = (
    "ABNORMAL", "INCREASED", "DECREASED", "RECURRENT", "REFRACTORY", "UNSPECIFIED", "SYNDROME",
)

# Small, documented list of related label terminology that MedDRA LLTs do
# not supply (PT -> [(term, required_expansions_or_None)]). These are
# RELATED concepts, not equivalents.
# An acronym only counts when one of its expansions (spelling variants
# allowed) occurs within ACRONYM_EXPANSION_WINDOW characters of it.
_HLH_EXPANSIONS = ("HEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS", "HAEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS")
CURATED_RELATED_TERMS: dict[str, list[tuple[str, tuple[str, ...] | None]]] = {
    "IMMUNE EFFECTOR CELL-ASSOCIATED HLH-LIKE SYNDROME": [
        ("HEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS", None),
        ("HAEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS", None),
        ("HLH", _HLH_EXPANSIONS),
    ],
    "IMMUNE EFFECTOR CELL-ASSOCIATED NEUROTOXICITY SYNDROME": [
        ("ICANS", ("IMMUNE EFFECTOR CELL-ASSOCIATED NEUROTOXICITY",)),
    ],
}
# Normalized characters around an acronym in which its expansion must occur
# (roughly the same or the neighbouring sentence, not anywhere in a section).
ACRONYM_EXPANSION_WINDOW = 300

# A MedDRA LLT written as an acronym (all capitals, at most this many
# letters, e.g. "VOD", "HLH") is not searched on its own -- an isolated
# acronym is ambiguous. Ordinary short words ("RASH") are searched; the PT
# itself always is. Curated acronyms count only with their expansion.
MAX_ACRONYM_LENGTH = 5

# Negation cues looked for in the same sentence, up to NEGATION_WINDOW words
# before the matched term. A hit only FLAGS the match for review.
NEGATION_CUES = ("NO", "NOT", "NONE", "WITHOUT", "NEITHER", "NOR", "ABSENCE OF", "NEGATIVE FOR", "RULED OUT")
NEGATION_WINDOW = 6
# Sections where a mention is usually not an adverse reaction of the drug.
NON_ADVERSE_REACTION_SECTIONS = ("contraindications", "drug_interactions")

# Singular/plural matching of the LAST word of a search term, by explicit
# English rules (no inflection library is available; no fuzzy matching):
# +S, +ES after S/X/Z/CH/SH, consonant+Y -> IES, -SIS -> -SES, the reverse
# for plural terms, and a few irregular medical plurals. Never applied to
# words ending in -ITIS, words under 4 letters or acronyms. A match found
# this way keeps its match type and gets match_variant "INFLECTION".
INFLECTION_MATCHING = True
_IRREGULAR_PLURALS = {"EMBOLUS": "EMBOLI", "THROMBUS": "THROMBI", "BACTERIUM": "BACTERIA", "FUNGUS": "FUNGI"}


def _word_inflections(word: str) -> list[str]:
    """Singular/plural form(s) of one normalized (upper-case) word; exactly
    one rule applies per word."""
    if len(word) < 4 or not word.isalpha() or word.endswith("ITIS"):
        return []
    if word in _IRREGULAR_PLURALS:
        return [_IRREGULAR_PLURALS[word]]
    for sing, plur in _IRREGULAR_PLURALS.items():
        if word == plur:
            return [sing]
    # already plural -> singular only
    if word.endswith("IES"):
        return [word[:-3] + "Y"]
    if word.endswith("SES") and len(word) > 5:
        return sorted({word[:-3] + "SIS", word[:-2]})  # METASTASES -> METASTASIS; VIRUSES -> VIRUS
    if word.endswith(("XES", "ZES", "CHES", "SHES")):
        return [word[:-2]]
    if word.endswith("S") and not word.endswith(("SS", "US", "IS")):
        return [word[:-1]]
    # singular -> plural
    if word.endswith("SIS"):
        return [word[:-3] + "SES"]
    if word.endswith(("S", "X", "Z", "CH", "SH")):
        return [word + "ES"]
    if word.endswith("Y") and word[-2] not in "AEIOU":
        return [word[:-1] + "IES"]
    return [word + "S"]


# Match provenance, most to least direct. MEDDRA_LLT = a current LLT under
# the PT: shares the PT but is not necessarily an exact clinical synonym
# (some LLTs are narrower / quasi-synonyms).
_MATCH_RANK = {"EXACT": 3, "MEDDRA_LLT": 2, "RELATED": 1}


_SENTENCE_PUNCT = ".;!?"
_LIST_PUNCT = ",:()[]/"


def normalize_medical_text(text: str) -> tuple[str, "array"]:
    """(normalized, index_map). NFKC, upper case, hyphens between letters or
    digits removed. Sentence punctuation (. ; ! ?) becomes a " . " token and
    list punctuation (, : ( ) [ ] /) a " , " token, so a phrase can never
    match ACROSS them ("COVID-19, pneumonia" is two items, not "COVID-19
    PNEUMONIA"); every other non-alphanumeric run becomes one space.
    index_map[i] is the position in `text` of normalized character i, so a
    match can be mapped back to the label's original wording."""
    import unicodedata
    from array import array

    text = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    idx = array("i")
    n = len(text)
    pending_space = False

    def emit(token: str, i: int) -> None:
        if out and out[-1] != " ":
            out.append(" ")
            idx.append(i)
        out.append(token)
        idx.append(i)

    for i, ch in enumerate(text):
        if ch.isalnum():
            if pending_space and out and out[-1] != " ":
                out.append(" ")
                idx.append(i)
            pending_space = False
            out.append(ch.upper())
            idx.append(i)
        elif ch == "-" and 0 < i < n - 1 and text[i - 1].isalnum() and text[i + 1].isalnum():
            continue  # VENO-OCCLUSIVE == VENOOCCLUSIVE
        elif ch in _SENTENCE_PUNCT or ch in _LIST_PUNCT:
            emit("." if ch in _SENTENCE_PUNCT else ",", i)
            pending_space = True
        else:
            pending_space = True
    return "".join(out), idx


def _norm(term: str) -> str:
    """Search-term form: same normalization, separators dropped (a term
    itself is one phrase)."""
    return " ".join(w for w in normalize_medical_text(term)[0].split() if w not in (".", ","))


def _phrase_regex(norm_term: str):
    import re

    return re.compile(r"(?<![A-Z0-9])" + re.escape(norm_term) + r"(?![A-Z0-9])")


_LLT_BY_PT: dict[str, list[str]] | None = None


def _meddra_llt_synonyms(con, reaction: str) -> list[str]:
    """Current MedDRA LLTs under the reaction's PT (excluding the PT itself),
    in MedDRA's original spelling (needed to recognise acronyms).
    Loaded once per process. core.meddra_pt: column00 pt_code, column01
    pt_name; core.meddra_llt: column01 llt_name, column02 pt_code, column09
    llt_currency. Some LLTs are narrower / quasi-synonyms, so a MEDDRA_LLT match
    should still be read with its matched_term."""
    global _LLT_BY_PT
    if _LLT_BY_PT is None:
        rows = con.execute(
            """
            SELECT UPPER(TRIM(p.column01)), TRIM(l.column01)
            FROM core.meddra_llt l JOIN core.meddra_pt p ON p.column00 = l.column02
            WHERE l.column09 = 'Y'
            """
        ).fetchall()
        _LLT_BY_PT = {}
        for pt, llt in rows:
            _LLT_BY_PT.setdefault(pt, []).append(llt)
    return [t for t in _LLT_BY_PT.get(reaction.upper(), []) if _norm(t) != _norm(reaction)]


def _search_terms(con, reaction: str) -> list[dict[str, Any]]:
    """Ordered list of {term, norm, match_type, source, requires}: the PT
    (EXACT), its current MedDRA LLTs (MEDDRA_LLT), qualifier-stripped forms
    and curated related terms (RELATED)."""
    terms: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(term, match_type, source, requires=None, variant="LITERAL"):
        nt = _norm(term)
        if not nt or nt in seen:
            return
        seen.add(nt)
        terms.append({"term": term.upper(), "norm": nt, "match_type": match_type, "source": source,
                      "requires": tuple(_norm(r) for r in requires) if requires else None,
                      "variant": variant})

    def is_acronym(term: str) -> bool:
        letters = term.replace(" ", "")
        return letters.isupper() and len(letters) <= MAX_ACRONYM_LENGTH

    add(reaction, "EXACT", "meddra_pt")
    # Longer (more specific) terms first within each match type, so the most
    # specific wording found is the one recorded.
    for llt in sorted(_meddra_llt_synonyms(con, reaction), key=len, reverse=True):
        if not is_acronym(llt):
            add(llt, "MEDDRA_LLT", "meddra_llt")
    related = []
    words = reaction.upper().split()
    while len(words) > 1 and words[-1] in _MEDDRA_QUALIFIER_SUFFIXES:
        words = words[:-1]
        related.append((" ".join(words), "qualifier_removed", None))
    related += [(t, "curated_mapping", req) for t, req in CURATED_RELATED_TERMS.get(reaction.upper(), [])]
    for term, source, req in sorted(related, key=lambda x: len(x[0]), reverse=True):
        add(term, "RELATED", source, req)

    if not INFLECTION_MATCHING:
        return terms
    # Inflected variants go right after the literal terms of the same match
    # type, so a literal match always wins within a type.
    ordered: list[dict[str, Any]] = []
    for mt in _MATCH_RANK:
        literal = [t for t in terms if t["match_type"] == mt]
        ordered += literal
        for t in literal:
            if t["requires"]:  # curated acronyms: never inflected
                continue
            words = t["norm"].split()
            for form in _word_inflections(words[-1]):
                nt = " ".join(words[:-1] + [form])
                if nt in seen:
                    continue
                seen.add(nt)
                ordered.append({**t, "term": nt, "norm": nt, "variant": "INFLECTION"})
    return ordered


# ---- label retrieval (cached per drug) ----------------------------------------

_LABEL_CACHE: dict[tuple[str, int, tuple[str, ...]], list[dict[str, Any]]] = {}


def _drug_labels(con, drug: "config.Drug", columns: tuple[str, ...]) -> list[dict[str, Any]]:
    """Latest version of each of the drug's label sets, newest first, with
    every section's original and normalized text. Reaction-independent, so
    retrieved and normalized once per drug per process."""
    key = (drug.canonical, config.DB_PATH.stat().st_mtime_ns, columns)
    if key in _LABEL_CACHE:
        return _LABEL_CACHE[key]

    brand_patterns = [p.strip("%").upper() for p in drug.name_patterns]
    brand_pred = " OR ".join(
        f"len(list_filter(\"openfda.generic_name\", x -> upper(x) LIKE {db.sql_literal('%' + p + '%')})) > 0 "
        f"OR len(list_filter(\"openfda.brand_name\", x -> upper(x) LIKE {db.sql_literal('%' + p + '%')})) > 0"
        for p in brand_patterns
    )
    select_cols = ", ".join(f'"{c}"' for c in columns)
    # Latest version of each label set only. The drug-name filter picks WHICH
    # sets belong to the drug; the latest version is then chosen among ALL
    # versions of each set. SPL version number first, effective_time next.
    rows = con.execute(
        f"""
        WITH drug_sets AS (
            SELECT DISTINCT set_id FROM core.label WHERE {brand_pred}
        ),
        ranked_labels AS (
            SELECT
                id, effective_time, set_id, {select_cols},
                ROW_NUMBER() OVER (
                    PARTITION BY set_id
                    ORDER BY TRY_CAST(version AS INTEGER) DESC NULLS LAST,
                             effective_time DESC NULLS LAST, id DESC
                ) AS rn
            FROM core.label
            WHERE set_id IN (SELECT set_id FROM drug_sets)
        )
        SELECT id, effective_time, set_id, {select_cols}
        FROM ranked_labels
        WHERE rn = 1
        ORDER BY effective_time DESC NULLS LAST, id
        """
    ).fetchall()

    labels = []
    for row in rows:
        sections = {}
        for col, value in zip(columns, row[3:]):
            text = " ".join(v for v in (value or []) if v)
            if text:
                norm, idx = normalize_medical_text(text)
                sections[col] = {"text": text, "norm": norm, "idx": idx}
        labels.append({"label_id": row[0], "effective_time": row[1], "set_id": row[2], "sections": sections})
    _LABEL_CACHE[key] = labels
    return labels


def _context_flags(section: str, norm: str, start: int) -> list[str]:
    """Review flags for a match at normalized position `start`."""
    flags = []
    if section in NON_ADVERSE_REACTION_SECTIONS:
        flags.append("NON_ADVERSE_REACTION_SECTION")
    # Same sentence only (back to the last " . " token), at most
    # NEGATION_WINDOW words before the term.
    sentence = norm[:start].rsplit(" . ", 1)[-1]
    before = [w for w in sentence.split() if w != ","][-NEGATION_WINDOW:]
    window = " " + " ".join(before) + " "
    if any(f" {cue} " in window for cue in NEGATION_CUES):
        flags.append("NEGATION_NEARBY")
    return flags


def _section_matches(col: str, sec: dict[str, Any], terms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match evidence for one label section, searching EVERY occurrence of
    every term (not just the first). Returns the best match -- highest-rank
    term found, its first UNFLAGGED occurrence if it has one -- and, when
    that best match is flagged, also the best unflagged match (possibly of a
    lower rank), so status_unflagged is correct and the flagged evidence is
    kept for auditing."""
    norm, idx, text = sec["norm"], sec["idx"], sec["text"]

    def evidence(t, m, flags):
        start, end = idx[m.start()], idx[m.end() - 1] + 1
        return {
            "match_type": t["match_type"],
            "match_variant": t["variant"],
            "matched_term": t["term"],
            "terminology_source": t["source"],
            "matched_text": text[start:end],
            "snippet": text[max(0, start - 150): end + 150],
            "context_flags": flags,
        }

    def acronym_ok(t, m) -> bool:
        if not t["requires"]:
            return True
        lo, hi = max(0, m.start() - ACRONYM_EXPANSION_WINDOW), m.end() + ACRONYM_EXPANSION_WINDOW
        window = norm[lo:hi]
        return any(_phrase_regex(r).search(window) for r in t["requires"])

    best = best_unflagged = None
    for t in terms:  # highest rank first; longer terms first within a rank
        first_flagged = first_unflagged = None
        for m in _phrase_regex(t["norm"]).finditer(norm):
            if not acronym_ok(t, m):
                continue
            flags = _context_flags(col, norm, m.start())
            if flags and first_flagged is None:
                first_flagged = evidence(t, m, flags)
            if not flags:
                first_unflagged = evidence(t, m, flags)
                break
        if best is None and (first_unflagged or first_flagged):
            best = first_unflagged or first_flagged
        if best_unflagged is None and first_unflagged:
            best_unflagged = first_unflagged
        if best is not None and best_unflagged is not None:
            break
    if best is None:
        return []
    return [best] if best is best_unflagged or best_unflagged is None else [best, best_unflagged]


_HLT_INDEX: tuple[dict[str, tuple[str, str]], dict[str, list[str]]] | None = None
_BROADER_CACHE: dict[tuple[str, int, str], dict[str, Any]] = {}
BROADER_MAX_MATCHES = 10


def _hlt_index(con):
    """PT name -> (HLT code, HLT name) on the PT's primary MedDRA path, and HLT code ->
    its primary-path PT names. core.meddra_hierarchy: column00 pt_code, column01
    hlt_code, column04 pt_name, column05 hlt_name, column11 primary_soc_fg. Secondary
    (multi-axial) links are left out: they bring in e.g. Malaria under 'Anaemias NEC'."""
    global _HLT_INDEX
    if _HLT_INDEX is None:
        rows = con.execute(
            "SELECT UPPER(TRIM(column04)), column01, TRIM(column05) FROM core.meddra_hierarchy WHERE column11 = 'Y'"
        ).fetchall()
        hlt_of, members = {}, {}
        for pt, hlt_code, hlt_name in rows:
            hlt_of.setdefault(pt, (hlt_code, hlt_name))
            members.setdefault(hlt_code, []).append(pt)
        _HLT_INDEX = (hlt_of, members)
    return _HLT_INDEX


def _broader_terms(con, reaction: str, own: set[str]) -> list[dict[str, Any]]:
    """Sibling PTs under the reaction's HLT and their current LLTs (not the reaction's own
    terms, no acronyms), longest first, with Tool 6's singular/plural forms."""
    hlt_of, members = _hlt_index(con)
    hlt = hlt_of.get(reaction.upper())
    if hlt is None:
        return []
    found: dict[str, dict[str, Any]] = {}
    for pt in members[hlt[0]]:
        if pt == reaction.upper():
            continue
        for term, source in [(pt, "meddra_hlt_sibling_pt")] + [(l, "meddra_hlt_sibling_llt") for l in _meddra_llt_synonyms(con, pt)]:
            letters = term.replace(" ", "")
            if letters.isupper() and len(letters) <= MAX_ACRONYM_LENGTH:
                continue
            nt = _norm(term)
            forms = [nt] + ([" ".join(nt.split()[:-1] + [f]) for f in _word_inflections(nt.split()[-1])] if INFLECTION_MATCHING else [])
            for form in forms:
                if form and form not in own and form not in found:
                    found[form] = {"term": term.upper(), "norm": form, "sibling_pt": pt, "source": source}
    return sorted(found.values(), key=lambda t: len(t["norm"]), reverse=True)


def _broader_concept(con, drug: "config.Drug", reaction: str, labels: list[dict[str, Any]],
                     own_terms: list[dict[str, Any]]) -> dict[str, Any]:
    """Does the label document the reaction's broader MedDRA concept (its HLT)?

    Kept apart from status: an exact/LLT/related match says the label names THIS
    reaction; a broader match only says the label names a sibling concept under the
    same HLT (e.g. 'somnolence' for ALTERED STATE OF CONSCIOUSNESS). So NOT_IDENTIFIED
    with BROADER_CONCEPT_FOUND is not evidence of novelty. Same normalization, whole-
    phrase matching and context flags as the main search."""
    import re

    hlt_of, _ = _hlt_index(con)
    hlt = hlt_of.get(reaction.upper())
    if hlt is None:
        return {"status": "NOT_ASSESSED", "reason": "reaction PT not in the MedDRA hierarchy", "hlt_code": None,
                "hlt_name": None, "terms_checked": 0, "matched_label_sets": 0, "status_unflagged": "NOT_ASSESSED",
                "matches": []}
    key = (drug.canonical, config.DB_PATH.stat().st_mtime_ns, f"{hlt[0]}|{reaction.upper()}")
    if key in _BROADER_CACHE:
        return _BROADER_CACHE[key]
    terms = _broader_terms(con, reaction, {t["norm"] for t in own_terms})
    out = {"hlt_code": hlt[0], "hlt_name": hlt[1], "terms_checked": len(terms), "matches": []}
    if not labels:
        out.update(status="NO_LABEL_FOUND", status_unflagged="NO_LABEL_FOUND", matched_label_sets=0)
    elif not terms:
        out.update(status="NONE_FOUND", status_unflagged="NONE_FOUND", matched_label_sets=0)
    else:
        by_norm = {t["norm"]: t for t in terms}
        # One alternation per label section, longest terms first (re tries alternatives in order).
        pattern = re.compile(r"(?<![A-Z0-9])(?:" + "|".join(re.escape(t["norm"]) for t in terms) + r")(?![A-Z0-9])")
        matched_sets, unflagged_found, matches = set(), False, []
        for label in labels:
            for col, sec in label["sections"].items():
                norm, idx, text = sec["norm"], sec["idx"], sec["text"]
                first_flagged = first_unflagged = None
                for m in pattern.finditer(norm):
                    flags = _context_flags(col, norm, m.start())
                    start, end = idx[m.start()], idx[m.end() - 1] + 1
                    t = by_norm[m.group(0)]
                    ev = {"section": col, "set_id": label["set_id"], "label_id": label["label_id"],
                          "effective_time": label["effective_time"], "matched_term": t["term"],
                          "sibling_pt": t["sibling_pt"], "terminology_source": t["source"],
                          "matched_text": text[start:end], "snippet": text[max(0, start - 150): end + 150],
                          "context_flags": flags}
                    if flags and first_flagged is None:
                        first_flagged = ev
                    if not flags:
                        first_unflagged = ev
                        break
                best = first_unflagged or first_flagged
                if best:
                    matched_sets.add(label["set_id"])
                    unflagged_found = unflagged_found or first_unflagged is not None
                    matches.append(best)
        found = "BROADER_CONCEPT_FOUND" if matches else "NONE_FOUND"
        out.update(status=found, status_unflagged=("BROADER_CONCEPT_FOUND" if unflagged_found else "NONE_FOUND"),
                   matched_label_sets=len(matched_sets),
                   # Unflagged matches first; capped, the count above is complete.
                   matches=sorted(matches, key=lambda m: bool(m["context_flags"]))[:BROADER_MAX_MATCHES])
    _BROADER_CACHE[key] = out
    return out


def known_safety_tool(con, signal: Signal) -> dict[str, Any]:
    """What does the drug's FDA labeling say about this reaction?
    Deterministic, terminology-aware text matching -- no LLM. It establishes
    what the label TEXT supports, not whether the association is causal or
    novel.

    Labels: latest version of each of the drug's label sets (set_id), all
    sections in config.AGENT_LABEL_COLUMNS; normalized once per drug.
    Search terms (_search_terms), matched as whole words/phrases on
    normalized text (case, punctuation, hyphen and Unicode insensitive):
      EXACT    the MedDRA PT itself
      MEDDRA_LLT  a current MedDRA LLT under that PT -- shares the PT but
                  is not necessarily an exact clinical synonym (some LLTs
                  are narrower); read matched_term
      RELATED     a broader qualifier-stripped form, or a curated related
                  concept (CURATED_RELATED_TERMS; acronyms only with an
                  expansion within ACRONYM_EXPANSION_WINDOW characters)
    Singular/plural forms of the last word are also tried (INFLECTION_
    MATCHING; explicit rules, see _word_inflections) -- same match type,
    match_variant "INFLECTION" instead of "LITERAL".
    Every occurrence is searched; per label section the best match is kept
    (unflagged occurrence preferred) plus, if that one is flagged, the best
    unflagged match.
    Each match keeps its label set / version / date, section, match type,
    matched term, the label's exact wording and a snippet. context_flags
    (NEGATION_NEARBY, NON_ADVERSE_REACTION_SECTION) mark matches to review
    -- a mention is not necessarily an adverse reaction of the drug.

    status (overall and per section) = best match type found: EXACT /
    MEDDRA_LLT / RELATED, else NOT_IDENTIFIED (no supported match -- not proof
    the label is silent on it) or NO_LABEL_FOUND; a section absent from
    every label set is NOT_PRESENT. status_unflagged = the same over matches
    with no context flag. These describe what was found, not a score."""
    cohort = _cohort_for(signal)
    drug = cohort.drug_by_name(signal.drug)
    columns = tuple(dict.fromkeys(config.AGENT_LABEL_COLUMNS))  # no duplicate columns

    labels = _drug_labels(con, drug, columns)
    terms = _search_terms(con, signal.reaction)

    sections_out: dict[str, dict[str, Any]] = {
        c: {"status": "NOT_PRESENT", "text": None, "text_set_id": None, "text_label_id": None,
            "text_effective_time": None, "matches": []}
        for c in columns
    }
    matched_sets_by_type: dict[str, set[str]] = {k: set() for k in _MATCH_RANK}
    best = best_unflagged = 0

    for label in labels:  # newest first
        for col, sec in label["sections"].items():
            out = sections_out[col]
            if out["text"] is None:  # representative text: newest label set with this section
                out["text"] = sec["text"]
                out["text_set_id"] = label["set_id"]
                out["text_label_id"] = label["label_id"]
                out["text_effective_time"] = label["effective_time"]
            for m in _section_matches(col, sec, terms):
                out["matches"].append({
                    "set_id": label["set_id"], "label_id": label["label_id"],
                    "effective_time": label["effective_time"], **m,
                })
                rank = _MATCH_RANK[m["match_type"]]
                matched_sets_by_type[m["match_type"]].add(label["set_id"])
                best = max(best, rank)
                if not m["context_flags"]:
                    best_unflagged = max(best_unflagged, rank)

    by_rank = {v: k for k, v in _MATCH_RANK.items()}
    for out in sections_out.values():
        if out["matches"]:
            out["status"] = by_rank[max(_MATCH_RANK[x["match_type"]] for x in out["matches"])]
        elif out["text"] is not None:
            out["status"] = "NOT_IDENTIFIED"

    if not labels:
        status = status_unflagged = "NO_LABEL_FOUND"
    else:
        status = by_rank.get(best, "NOT_IDENTIFIED")
        status_unflagged = by_rank.get(best_unflagged, "NOT_IDENTIFIED")

    return {
        "drug": drug.canonical,
        "reaction": signal.reaction,
        "search_terms": [{k: t[k] for k in ("term", "match_type", "source", "variant")} for t in terms],
        "label_records_checked": len(labels),
        "label_sets_checked": len({l["set_id"] for l in labels}),
        "matched_label_sets": len(set().union(*matched_sets_by_type.values())),
        "matched_label_sets_by_type": {k: len(v) for k, v in matched_sets_by_type.items()},
        "columns_checked": list(columns),
        "status": status,
        "status_unflagged": status_unflagged,
        "sections": sections_out,
        # Broader MedDRA concept (HLT siblings), kept apart from status; see _broader_concept.
        "broader_concept": _broader_concept(con, drug, signal.reaction, labels, terms),
    }


TOOL_REGISTRY = {
    "temporal": temporal_tool,
    "drug_class": drug_class_tool,
    "disease_context": disease_context_tool,
    "comedication": comedication_tool,
    "severity": severity_tool,
    "known_safety": known_safety_tool,
}
