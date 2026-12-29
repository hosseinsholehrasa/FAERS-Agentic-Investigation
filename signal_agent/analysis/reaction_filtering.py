#!/usr/bin/env python3
"""MedDRA hierarchy coverage and reaction records retained after filtering (manuscript data preparation).

Counted before de-duplication, as the manuscript reports them.

    python3 -m signal_agent.analysis.reaction_filtering
"""
from signal_agent import config, db
from signal_agent.stage0_preprocessing import event_ontology, faers_dedup
from signal_agent.stage1_signal_detection.disproportionality import build_cohort_exposure_view

COHORTS = ["MYELOMA", "LEUKEMIA", "LYMPHOMA"]

con = db.connect(read_only=True)
config.DEDUPLICATE_REPORTS = False  # exposes the faers_event_* views without removing duplicates
faers_dedup.attach(con)
event_ontology.build_event_soc_lookup(con)

# ---- full-FAERS MedDRA hierarchy coverage ----
total_distinct = con.execute("""
    SELECT COUNT(DISTINCT UPPER(TRIM(reactionmeddrapt)))
    FROM core.event_reactions
    WHERE reactionmeddrapt IS NOT NULL AND TRIM(reactionmeddrapt) <> ''
""").fetchone()[0]

matched_distinct = con.execute("""
    SELECT COUNT(DISTINCT UPPER(TRIM(r.reactionmeddrapt)))
    FROM core.event_reactions r
    WHERE r.reactionmeddrapt IS NOT NULL AND TRIM(r.reactionmeddrapt) <> ''
      AND EXISTS (SELECT 1 FROM event_soc_lookup s WHERE s.reaction = UPPER(TRIM(r.reactionmeddrapt)))
""").fetchone()[0]

print(f"FULL FAERS: {total_distinct} distinct reaction terms, {matched_distinct} resolve in MedDRA hierarchy "
      f"({100*matched_distinct/total_distinct:.1f}%)")

print()
for cname in COHORTS:
    cohort = config.get_cohort(cname)
    build_cohort_exposure_view(con, cohort)

    # distinct reaction terms among this cohort's reaction records
    cohort_total_distinct = con.execute("""
        SELECT COUNT(DISTINCT UPPER(TRIM(r.reactionmeddrapt)))
        FROM core.event_reactions r
        JOIN cohort_drug_exposure e ON e.report_id = r.report_id
        WHERE r.reactionmeddrapt IS NOT NULL AND TRIM(r.reactionmeddrapt) <> ''
    """).fetchone()[0]

    cohort_matched_distinct = con.execute("""
        SELECT COUNT(DISTINCT UPPER(TRIM(r.reactionmeddrapt)))
        FROM core.event_reactions r
        JOIN cohort_drug_exposure e ON e.report_id = r.report_id
        WHERE r.reactionmeddrapt IS NOT NULL AND TRIM(r.reactionmeddrapt) <> ''
          AND EXISTS (SELECT 1 FROM event_soc_lookup s WHERE s.reaction = UPPER(TRIM(r.reactionmeddrapt)))
    """).fetchone()[0]

    # reaction RECORDS (report_id, reaction) retained after excluded_reaction_terms filtering
    excluded = event_ontology.excluded_reaction_terms(cohort)
    excluded_sql = ", ".join(db.sql_literal(t) for t in sorted(excluded))

    records_before = con.execute("""
        SELECT COUNT(DISTINCT (r.report_id, UPPER(TRIM(r.reactionmeddrapt))))
        FROM core.event_reactions r
        JOIN cohort_drug_exposure e ON e.report_id = r.report_id
        WHERE r.reactionmeddrapt IS NOT NULL AND TRIM(r.reactionmeddrapt) <> ''
    """).fetchone()[0]

    records_after = con.execute(f"""
        SELECT COUNT(DISTINCT (r.report_id, UPPER(TRIM(r.reactionmeddrapt))))
        FROM core.event_reactions r
        JOIN cohort_drug_exposure e ON e.report_id = r.report_id
        WHERE r.reactionmeddrapt IS NOT NULL AND TRIM(r.reactionmeddrapt) <> ''
          AND UPPER(TRIM(r.reactionmeddrapt)) NOT IN ({excluded_sql})
    """).fetchone()[0]

    print(f"{cname}:")
    print(f"  MedDRA hierarchy coverage: {cohort_matched_distinct}/{cohort_total_distinct} distinct terms "
          f"({100*cohort_matched_distinct/cohort_total_distinct:.1f}%)")
    print(f"  reaction records retained after event-term filtering: {records_after}/{records_before} "
          f"({100*records_after/records_before:.1f}%)")
    print()

con.close()
