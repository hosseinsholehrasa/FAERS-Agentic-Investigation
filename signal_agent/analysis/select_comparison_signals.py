#!/usr/bin/env python3
"""The 100 signals used for the cross-model comparison: a 10-signal coverage sample (--pilot-size 10) followed
by 90 drawn at random, with a fixed seed, from the rest of the Stage 2 audit.

    python3 -m signal_agent.analysis.select_comparison_signals AUDIT.json PILOT.selection.json OUT.selection.json

Run the three models on them with: python3 -m signal_agent.stage3_agent --selection OUT.selection.json ...
"""
import hashlib, json, random, sys
audit, pilot, out = sys.argv[1:4]
SEED = 20261114
ids = sorted(e['signal_id'] for e in json.load(open(audit)))
first = json.load(open(pilot))['signal_ids']
rest = [i for i in ids if i not in set(first)]
chosen = first + random.Random(SEED).sample(rest, 90)
json.dump({'strategy': 'pilot10-plus-random90', 'seed': SEED, 'size': len(chosen), 'source_count': len(ids),
           'pilot_selection': pilot, 'signal_ids': chosen,
           'selection_sha256': hashlib.sha256(json.dumps(chosen).encode()).hexdigest(),
           'limitations': 'The first 10 are a coverage sample; the other 90 are a seeded random sample of the SOC-filtered audit.'},
          open(out, 'w'), indent=2)
print(len(chosen), len(set(chosen)))
