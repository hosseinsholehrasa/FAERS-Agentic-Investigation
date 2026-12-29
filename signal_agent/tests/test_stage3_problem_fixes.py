"""Number checks, abstract sentences, JSON extraction, targeted retries and pilot sampling."""
import json
import tempfile
import unittest
from pathlib import Path

from signal_agent.stage3_agent.agent import extract_json, run_agent
from signal_agent.stage3_agent.memory import ResearchMemory
from signal_agent.stage3_agent.pilot import select_pilot
from signal_agent.stage3_agent.schemas import COMPONENTS, EvidenceValidationError, SignalAnalysis, validate
from signal_agent.tests.test_stage3 import External, FakeModel, entry

CATALOG = [
    {'id': 'E1', 'statement': 'Case count = 12', 'values': [12], 'paths': []},
    {'id': 'E2', 'statement': 'Death: 0.2341 of cases vs 0.1000 of non-cases', 'values': [0.2341, 0.1], 'paths': []},
    {'id': 'E3', 'statement': 'Any co-medication difference -0.1541, cases lower', 'values': [-0.1541], 'paths': []},
    {'id': 'E4', 'statement': 'ROR = 2.35 (95% CI 1.10 to 5.00)', 'values': [2.3456, 1.1, 5.0], 'paths': []},
    {'id': 'P1', 'statement': 'PMID 555: "A study"', 'values': ['555'], 'paths': [], 'record': 'PMID 555'},
    {'id': 'P2', 'statement': 'PMID 555 abstract: "Cytokine release syndrome occurred in 84% of patients."',
     'values': [], 'paths': [], 'record': 'PMID 555', 'evidential': True},
]


def interpreted(text, *ids):
    data = {component: {'text': 'The reports warrant review.', 'evidence_ids': ['E1']} for component in COMPONENTS}
    data['temporal'] = {'text': text, 'evidence_ids': list(ids) or ['E1']}
    return data


class NumberChecks(unittest.TestCase):
    def ok(self, text, *ids):
        return validate(interpreted(text, *ids), CATALOG, SignalAnalysis)

    def bad(self, text, *ids):
        with self.assertRaises(EvidenceValidationError) as caught:
            validate(interpreted(text, *ids), CATALOG, SignalAnalysis)
        return caught.exception

    def test_rounding_percentages_and_sign(self):
        self.ok('Death was reported in 23.4% of cases.', 'E2')
        self.ok('Death was reported in 23% of cases.', 'E2')
        self.ok('The death proportion was 0.23.', 'E2')
        self.ok('The ROR was 2.35.', 'E4')
        self.ok('Co-medication was 15.4 percentage points lower in cases.', 'E3')

    def test_wrong_or_vague_numbers_still_fail(self):
        self.assertIn('25%', str(self.bad('Death was reported in 25% of cases.', 'E2')))
        self.bad('The ROR was 2.', 'E4')  # a whole number cannot stand for 2.3456
        self.bad('The ROR was 2.4567.', 'E4')

    def test_names_and_labels_are_not_quantities(self):
        self.ok('Tool 6 and COVID-19 context; grade 3 events; phase 2 trials; ROR 2.35 (E4).', 'E4')
        self.ok('Tool 6 found no label match; IL-6 and COVID-19 may confound.')
        self.bad('Only 7 reports had known status.')  # 7 is in no evidence item

    def test_abstract_sentence_items(self):
        self.ok('PMID 555 reports CRS in 84% of patients.', 'P2')  # the sentence item covers the PMID and its numbers
        self.bad('PMID 555 reports CRS in 90% of patients.', 'P2')
        self.bad('PMID 556 reports CRS.', 'P2')  # a PMID that is not the cited record


class ExtractJson(unittest.TestCase):
    def test_fences_and_surrounding_text(self):
        self.assertEqual(extract_json('{"a": 1}'), ({'a': 1}, 'none'))
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), ({'a': 1}, 'code_fence_removed'))
        self.assertEqual(extract_json('Here it is: {"a": {"b": 2}} done'), ({'a': {'b': 2}}, 'surrounding_text_removed'))
        with self.assertRaises(json.JSONDecodeError):
            extract_json('no json')


class TargetedRetries(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = ResearchMemory(Path(self.tmp.name) / 'memory.duckdb')

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_retry_sees_own_rejected_answer_only(self):
        class Recording(FakeModel):
            prompts = []

            def generate(self, prompt, **kwargs):
                self.prompts.append(prompt)
                value = json.loads(super().generate(prompt, **kwargs))
                if self.calls[-1] == 'signal_analyst':
                    value['unexpected'] = 'ANALYST-MARKER'
                elif self.calls.count('external_evidence_researcher') == 1 and self.calls[-1] == 'external_evidence_researcher':
                    value['core_association']['rationale']['evidence_ids'] = ['RESEARCHER-MARKER']
                return json.dumps(value)
        model = Recording(fail_once=False)
        result = run_agent(entry(), model, self.memory, checkpoint_path=Path(self.tmp.name) / 'c.sqlite3',
                           external_client=External())
        analyst = [p for p in model.prompts if '\nRole: signal_analyst\n' in p]
        researcher = [p for p in model.prompts if '\nRole: external_evidence_researcher\n' in p]
        self.assertNotIn('Previous response', analyst[0])
        self.assertIn('ANALYST-MARKER', analyst[1])  # the retry shows the rejected answer
        self.assertIn('RESEARCHER-MARKER', researcher[1])
        self.assertNotIn('ANALYST-MARKER', researcher[0])  # Agent 1's errors are not Agent 2's to fix
        self.assertEqual((result['status'], result['completeness']), ('FAILED', 'PARTIAL'))


class PilotSampling(unittest.TestCase):
    def test_seeded_not_alphabetical(self):
        entries = [dict(entry(drug='D%d' % (i % 4), reaction=chr(65 + i % 26) + str(i)),
                        **{'candidate_signal': {**entry()['candidate_signal'], 'drug': 'D%d' % (i % 4),
                                                'reaction': chr(65 + i % 26) + str(i), 'a': i}})
                   for i in range(60)]
        first, manifest = select_pilot(entries, 5)
        self.assertEqual(manifest['seed'], 20261114)
        self.assertEqual(first, select_pilot(list(reversed(entries)), 5)[0])
        self.assertNotEqual([e['signal_id'] for e in first], [e['signal_id'] for e in select_pilot(entries, 5, seed=1)[0]])


if __name__ == '__main__':
    unittest.main()
