#!/usr/bin/env python3
"""Cohort funnel (manuscript candidate-signal table): drugs, exposure reports and drug x reaction search space.

Counts use de-duplicated FAERS, as Stage 1 does. Stage 1 and final signal counts are printed by run_pipeline.

    python3 -m signal_agent.analysis.candidate_funnel
"""
from signal_agent import config, db
from signal_agent.stage0_preprocessing import faers_dedup
from signal_agent.stage1_signal_detection.disproportionality import (build_cohort_exposure_view,
                                                                    build_cohort_reactions_view)

con = db.connect(read_only=True)
faers_dedup.attach(con)
for name in ("MYELOMA", "LEUKEMIA", "LYMPHOMA"):
    cohort = config.get_cohort(name)
    build_cohort_exposure_view(con, cohort)
    build_cohort_reactions_view(con, cohort)
    reports = con.execute("SELECT COUNT(DISTINCT report_id) FROM cohort_drug_exposure").fetchone()[0]
    reactions = con.execute("SELECT COUNT(DISTINCT reaction) FROM cohort_reactions").fetchone()[0]
    print(f"{name}: {len(cohort.drugs)} drugs, {reports:,} exposure reports, {reactions:,} reactions, "
          f"{len(cohort.drugs) * reactions:,} drug x reaction pairs")
con.close()
