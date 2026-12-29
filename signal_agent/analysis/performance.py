#!/usr/bin/env python3
"""Stage 1 and Stage 2 run time and peak memory for one cohort (manuscript computational-performance table).

Runs run_pipeline.main() unchanged, with config.OUTPUT_DIR pointed at a separate folder so Stage 1 recomputes
from the database instead of loading existing candidate files. Stage 1 = generate_candidate_signals (SQL
counts, GPS fit, EBGM05) plus candidate selection; Stage 2 = the six tools on every candidate, i.e. the rest of
the run. Peak RAM = the largest total PSS (proportional set size: shared pages such as DuckDB's mapped database
split among the processes sharing them) of this process and all its workers, sampled each second; the summed RSS,
which counts shared pages once per worker and so overstates, is reported alongside.
The cached deduplication and cohort databases are reused (built once, not part of either stage).

    python3 -m signal_agent.analysis.performance MYELOMA OUT_DIR --workers 32
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import psutil

from signal_agent import config, run_pipeline


class Sampler(threading.Thread):
    """Total PSS and RSS of this process tree, once a second; peak per phase."""

    def __init__(self):
        super().__init__(daemon=True)
        self.phase, self.stop = 'stage1', threading.Event()
        self.peak = {(phase, kind): 0 for phase in ('stage1', 'stage2') for kind in ('pss', 'rss')}

    def totals(self):
        root = psutil.Process()
        pss = rss = 0
        for p in [root, *root.children(recursive=True)]:
            try:
                info = p.memory_full_info()  # reads /proc/PID/smaps_rollup
                pss, rss = pss + info.pss, rss + info.rss
            except psutil.Error:
                pass
        return pss, rss

    def run(self):
        while not self.stop.is_set():
            pss, rss = self.totals()
            phase = self.phase
            self.peak[phase, 'pss'] = max(self.peak[phase, 'pss'], pss)
            self.peak[phase, 'rss'] = max(self.peak[phase, 'rss'], rss)
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cohort')
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR = args.out_dir  # read at run time by run_pipeline; forked workers inherit it

    sampler, marks = Sampler(), {}
    original = run_pipeline.generate_candidate_signals

    def timed_stage1(*a, **k):
        marks['stage1_start'] = time.time()
        result = original(*a, **k)
        marks['stage1_detected'] = len(result)
        return result
    run_pipeline.generate_candidate_signals = timed_stage1

    original_run = run_pipeline.run_deterministic

    def first_stage2_call(*a, **k):  # serial path: the first tool call marks the start of Stage 2
        marks.setdefault('stage2_start', time.time())
        sampler.phase = 'stage2'
        return original_run(*a, **k)
    run_pipeline.run_deterministic = first_stage2_call

    original_log = run_pipeline._log

    def log(message=''):  # parallel path: the "Investigating N candidate signals" line marks the start of Stage 2
        if message.startswith('Investigating '):
            marks.setdefault('stage2_start', time.time())
            sampler.phase = 'stage2'
        original_log(message)
    run_pipeline._log = log

    sys.argv = ['run_pipeline', '--cohort', args.cohort, '--workers', str(args.workers)]
    sampler.start()
    started = time.time()
    status = run_pipeline.main()
    ended = time.time()
    sampler.stop.set()
    sampler.join()

    audit = next(args.out_dir.glob(f'deterministic/audit_trail_{args.cohort.lower()}_*socfiltered*.json'))
    n_signals = len(json.loads(audit.read_text()))
    stage1 = marks['stage2_start'] - marks.get('stage1_start', started)
    stage2 = ended - marks['stage2_start']
    gib = 1024 ** 3
    result = {
        'cohort': args.cohort, 'workers': args.workers, 'exit_status': status,
        'stage1_seconds': round(stage1, 1), 'stage1_peak_ram_gib': round(sampler.peak['stage1', 'pss'] / gib, 2),
        'stage1_peak_rss_sum_gib': round(sampler.peak['stage1', 'rss'] / gib, 2),
        'stage1_pairs_passing_rule': marks.get('stage1_detected'), 'stage1_candidates_soc_filtered': n_signals,
        'stage2_seconds': round(stage2, 1), 'stage2_peak_ram_gib': round(sampler.peak['stage2', 'pss'] / gib, 2),
        'stage2_peak_rss_sum_gib': round(sampler.peak['stage2', 'rss'] / gib, 2), 'ram_measure': 'PSS summed over all processes',
        'stage2_signals_processed': n_signals,
        'stage2_seconds_per_signal_wall': round(stage2 / n_signals, 3) if n_signals else None,
        'stage2_seconds_per_signal_worker': round(stage2 * args.workers / n_signals, 3) if n_signals else None,
        'total_seconds': round(ended - started, 1),
        'host_cpus': psutil.cpu_count(), 'host_ram_gib': round(psutil.virtual_memory().total / gib, 1),
    }
    (args.out_dir / f'measurement_{args.cohort.lower()}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
