import unittest

from signal_agent.stage3_agent.compact_evidence import build_compact_evidence, build_derived
from signal_agent.stage3_agent.schemas import resolve


def leaves(value, path=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from leaves(child, f'{path}/{i}')
    else:
        yield path, value


def entry():
    years = [{'year': 2010 + i, 'drug_reports': 100, 'case_reports': i, 'case_rate': i / 100} for i in range(8)]
    co = [{'co_drug': f'D{i}', 'case_count': 2 if i == 0 else 50, 'noncase_count': 10, 'case_prevalence': 0.1,
           'noncase_prevalence': 0.1, 'prevalence_difference': 0.9 if i == 0 else i / 100, 'low_count_warning': i == 0}
          for i in range(8)]
    match = lambda flags, kind: {'match_type': kind, 'matched_text': 'x', 'snippet': 's', 'context_flags': flags, 'set_id': 'id'}
    return {'signal_id': 'MYELOMA::A::B', 'candidate_signal': {'drug': 'A', 'reaction': 'B', 'cohort': 'MYELOMA', 'drug_class': 'C', 'a': 9},
            'evidence_profile': {
                'statistical_signal': {'a': 9, 'ror': 2.0, 'ebgm': 1.5},
                'temporal_evidence': {'persistence_fraction': 0.5, 'by_year': years, 'trend': 'STABLE'},
                'comedication_dependency': {'any_comedication_prevalence_difference': 0.1, 'co_drugs': co},
                'known_safety': {'status': 'EXACT', 'sections': {
                    'boxed_warning': {'status': 'NOT_IDENTIFIED', 'text': 'long ' * 5000, 'matches': []},
                    'adverse_reactions': {'status': 'EXACT', 'text': 'long ' * 5000,
                                          'matches': [match(['NEGATION_NEARBY'], 'EXACT'), match([], 'RELATED'), match([], 'EXACT')]}}},
                'action_log': [{'step': 0}]}}


class CompactEvidenceTests(unittest.TestCase):
    def test_every_compact_value_resolves_identically_in_full_source(self):
        e = entry()
        source = {'current': e, 'derived': build_derived(e)}
        for path, value in leaves({'current': build_compact_evidence(e)}):
            original = resolve(source, path)
            self.assertIs(type(original), type(value), path)
            self.assertEqual(original, value, path)

    def test_selection_is_informative_and_bounded(self):
        c = build_compact_evidence(entry())['evidence_profile']
        self.assertEqual(list(c['temporal_evidence']['by_year']), ['3', '4', '5', '6', '7'])  # recent years
        self.assertEqual(build_derived(entry())['temporal_evidence']['earlier_years_summary']['n_years'], 3)
        co = list(c['comedication_dependency']['co_drugs'])
        self.assertEqual(len(co), 5)
        self.assertNotIn('0', co)  # low-count drug cannot dominate despite the largest difference
        matches = c['known_safety']['sections']['adverse_reactions']['matches']
        self.assertEqual(sorted(matches), ['1', '2'])  # unflagged matches first
        self.assertNotIn('boxed_warning', c['known_safety']['sections'])
        self.assertNotIn('text', c['known_safety']['sections']['adverse_reactions'])
        self.assertNotIn('action_log', c)
        self.assertNotIn('ebgm', c['statistical_signal'])


if __name__ == '__main__':
    unittest.main()
