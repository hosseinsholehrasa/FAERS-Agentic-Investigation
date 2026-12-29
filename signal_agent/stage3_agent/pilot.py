"""Deterministic coverage sampling, frozen before any Stage 3 model outputs exist."""
import hashlib
import json
import random

DEFAULT_SEED = 20261114


def _status(value):
    return ','.join(map(str, value)) if isinstance(value, list) else str(value)


def select_pilot(entries, size=10, seed=DEFAULT_SEED):
    """Greedy coverage of evidence strata; ties broken by a seeded shuffle.

    The shuffle starts from signal_id order, so the sample depends only on the
    audit contents and the seed, never on input order or on alphabetical names.
    """
    if not 1 <= size <= len(entries):
        raise ValueError('Pilot size must be positive and no larger than the audit')
    ordered = sorted(entries, key=lambda e: e['signal_id'])
    random.Random(seed).shuffle(ordered)
    counts = sorted(e['candidate_signal'].get('a', 0) for e in ordered)
    low, high = counts[len(counts) // 4], counts[3 * len(counts) // 4]

    def strata(e):
        c, p = e['candidate_signal'], e['evidence_profile']
        count = c.get('a', 0)
        tags = {f'count:{"low" if count <= low else "high" if count >= high else "middle"}',
                'label:' + _status((p.get('known_safety') or {}).get('status', 'MISSING')),
                'class:' + _status((p.get('class_evidence') or {}).get('data_status', 'MISSING')),
                'temporal:' + _status((p.get('temporal_evidence') or {}).get('trend', 'MISSING')),
                'drug_class:' + str(c.get('drug_class'))}
        if any(p.get(k) is None for k in ('temporal_evidence', 'class_evidence', 'disease_context',
                                          'comedication_dependency', 'patient_severity', 'known_safety')):
            tags.add('missing_tool')
        return tags

    tags = [strata(e) for e in ordered]
    chosen, covered, drugs, reactions = [], set(), set(), set()
    while len(chosen) < size:
        taken = set(chosen)
        # max() keeps the first best candidate, i.e. the earliest in the seeded order.
        best = max((i for i in range(len(ordered)) if i not in taken), key=lambda i: (
            len(tags[i] - covered), ordered[i]['candidate_signal']['drug'] not in drugs,
            ordered[i]['candidate_signal']['reaction'] not in reactions))
        chosen.append(best)
        covered.update(tags[best])
        drugs.add(ordered[best]['candidate_signal']['drug'])
        reactions.add(ordered[best]['candidate_signal']['reaction'])
    selected = [ordered[i] for i in chosen]
    manifest = {'strategy': 'coverage-greedy-seeded-v2', 'seed': seed, 'size': size, 'source_count': len(entries),
                'coverage': sorted(covered), 'signal_ids': [e['signal_id'] for e in selected],
                'selection_sha256': hashlib.sha256(json.dumps([e['signal_id'] for e in selected]).encode()).hexdigest(),
                'limitations': 'Coverage sample, not a random or statistically representative evaluation set; selection uses Stage 1/2 only.'}
    return selected, manifest
