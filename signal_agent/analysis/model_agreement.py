#!/usr/bin/env python3
"""Cross-model comparison (manuscript model-comparison table), from Stage 3 report CSVs. No model calls.

Input is each run's claim_assessments.csv (written by signal_agent.stage3_agent.report). Every run is
restricted to the signal IDs of the FIRST comparison run, so the reference may be a larger run (for example a
full cohort) that contains the comparison signals. Agreement and Cohen's kappa use only claims that are
validated (not NOT_VALIDATED) in both the reference and the compared model. The six tool claims are pooled
for the component-level values. Validation, LLM-call and token figures come from the signal_summary.csv next to
each claim_assessments.csv. The manuscript's reference is GPT-6-Luna's full myeloma run, restricted to the 100
comparison signals.

    python3 -m signal_agent.analysis.model_agreement REFERENCE.csv OTHER.csv [OTHER.csv ...]
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

CORE = 'Core drug-reaction association'


def load(path):
    csv.field_size_limit(sys.maxsize)
    with open(path, newline='', encoding='utf-8') as handle:
        return {(row['signal_id'], row['claim']): row['assessment'] for row in csv.DictReader(handle)}


def agreement(pairs):
    """(n, percent agreement, Cohen's kappa) for a list of (reference, other) labels."""
    n = len(pairs)
    if not n:
        return 0, None, None
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[label] * right[label] for label in left) / n ** 2
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return n, 100 * observed, kappa


def summarize(run):
    core = [v for (_, claim), v in run.items() if claim == CORE]
    tools = [(signal, v) for (signal, claim), v in run.items() if claim != CORE]
    per_signal = Counter(signal for signal, v in tools if v == 'SUPPORTED')
    return {
        'signals': len({signal for signal, _ in run}),
        'core_supported': core.count('SUPPORTED'),
        'core_not_validated': core.count('NOT_VALIDATED'),
        'tool_claims': len(tools),
        'tool_supported': sum(v == 'SUPPORTED' for _, v in tools),
        'tool_not_validated': sum(v == 'NOT_VALIDATED' for _, v in tools),
        **{f'signals_ge{k}_supported': sum(c >= k for c in per_signal.values()) for k in (1, 2, 3)},
    }


def run_metrics(claims_path, signals):
    path = Path(claims_path).with_name('signal_summary.csv')
    with open(path, newline='', encoding='utf-8') as handle:
        rows = [row for row in csv.DictReader(handle) if row['signal_id'] in signals]
    return {
        'validated': sum(row['validation_status'] == 'VALIDATED' for row in rows),
        'all_statements_validated': sum(row['statements_status'] == 'ALL_STATEMENTS_VALIDATED' for row in rows),
        'mean_llm_calls': round(sum(float(row['llm_calls']) for row in rows) / len(rows), 2),
        'mean_tokens': round(sum(float(row['tokens']) for row in rows) / len(rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('reference')
    parser.add_argument('others', nargs='+')
    args = parser.parse_args()
    runs = {path: load(path) for path in [args.reference, *args.others]}
    signals = {signal for signal, _ in runs[args.others[0]]}
    runs = {path: {k: v for k, v in run.items() if k[0] in signals} for path, run in runs.items()}
    for path, run in runs.items():
        missing = signals - {signal for signal, _ in run}
        if missing:
            raise SystemExit(f'{path}: {len(missing)} of {len(signals)} comparison signals are missing')
        print(path)
        for name, value in {**run_metrics(path, signals), **summarize(run)}.items():
            print(f'  {name:24} {value}')
        if path == args.reference:
            continue
        reference = runs[args.reference]
        for label, is_core in (('core', True), ('component', False)):
            pairs = [(reference[k], v) for k, v in run.items()
                     if (k[1] == CORE) == is_core and 'NOT_VALIDATED' not in (v, reference[k])]
            n, percent, kappa = agreement(pairs)
            print(f'  {label + " agreement":24} {percent:.1f}%  kappa={kappa:.2f}  n={n}')


if __name__ == '__main__':
    main()
