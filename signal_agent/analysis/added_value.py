#!/usr/bin/env python3
"""Stage 1 signal strength (EBGM05) versus Stage 3 external support (manuscript added-value table).

Uses validated signals only; NOT_VALIDATED core assessments are left out of the core-support rates.
Each cohort needs its Stage 3 report's signal_summary.csv. The candidate files are read from signal_agent/output.

    python3 -m signal_agent.analysis.added_value MYELOMA=REPORT_DIR LEUKEMIA=REPORT_DIR LYMPHOMA=REPORT_DIR
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from signal_agent import config

if len(sys.argv) < 2 or not all('=' in a for a in sys.argv[1:]):
    sys.exit(__doc__)
RUNS = dict(a.split('=', 1) for a in sys.argv[1:])
out = {}
for cohort, run in RUNS.items():
    cands = json.loads((config.OUTPUT_DIR / f'candidate_signals_{cohort.lower()}_socfiltered_dedup.json').read_text())
    stats = {f'{cohort}::{c["drug"]}::{c["reaction"]}': c for c in cands}
    rows = [r for r in csv.DictReader(open(Path(run) / 'signal_summary.csv'))
            if r['validation_status'] == 'VALIDATED' and r['signal_id'] in stats]
    e = np.array([stats[r['signal_id']]['ebgm05'] for r in rows])
    a = np.array([stats[r['signal_id']]['a'] for r in rows])
    n_sup = np.array([int(r['supported_components']) for r in rows])
    core = np.array([r['core_association'] for r in rows])
    assessed = core != 'NOT_VALIDATED'
    sup = core == 'SUPPORTED'
    q1, q3 = np.quantile(e, [0.25, 0.75])
    top, bottom = e >= q3, e <= q1
    rate = lambda m: round(100 * sup[m & assessed].sum() / (m & assessed).sum(), 1)
    k = int(round(0.1 * len(e)))
    top10 = np.argsort(-e)[:k]
    rho_e, p_e = spearmanr(e, n_sup)
    rho_a, p_a = spearmanr(a, n_sup)
    out[cohort] = {
        'signals': len(rows),
        'core_support_top_quartile_pct': rate(top), 'core_support_bottom_quartile_pct': rate(bottom),
        'spearman_ebgm05_vs_supported_components': [round(rho_e, 3), float(f'{p_e:.2g}')],
        'spearman_case_count_vs_supported_components': [round(rho_a, 3), float(f'{p_a:.2g}')],
        'bottom_quartile_core_supported': int(sup[bottom & assessed].sum()),
        'bottom_quartile_signals': int(bottom.sum()),
        'top10pct_ebgm05_core_supported': f'{int(sup[top10].sum())}/{k}',
        'core_supported_in_top10pct_ebgm05': f'{int(sup[top10].sum())}/{int(sup.sum())}',
    }
print(json.dumps(out, indent=1))
