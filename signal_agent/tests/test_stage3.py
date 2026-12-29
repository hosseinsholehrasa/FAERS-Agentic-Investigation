import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from signal_agent.stage3_agent.agent import run_agent
from signal_agent.stage3_agent.evidence_catalog import build_catalog
from signal_agent.stage3_agent.memory import ResearchMemory
from signal_agent.stage3_agent.schemas import ASSESSED, COMPONENTS, SignalAnalysis, resolve, validate


def entry(drug='DRUG', reaction='EVENT', cohort='MYELOMA'):
    return {'signal_id': f'{cohort}::{drug}::{reaction}',
            'candidate_signal': {'drug': drug, 'reaction': reaction, 'cohort': cohort, 'drug_class': 'CLASS'},
            'evidence_profile': {'statistical_signal': {'a': 12}, 'known_safety': {'status': 'EXACT'}}}


def finding():
    return {'text': 'The reports warrant review.', 'evidence_ids': ['E1']}


def label_item():
    """ID of the Tool 6 label-status item in entry()'s catalog."""
    return next(i['id'] for i in build_catalog({'current': entry()}) if i.get('topic') == 'label_status')


def analysis():
    """Agent 1: one integrated finding; Tool 6 cites its own label item."""
    value = {component: finding() for component in COMPONENTS}
    value['known_safety'] = {'text': 'The label documents the reaction.', 'evidence_ids': [label_item()]}
    return value


def evaluations(category='NOT_FOUND'):
    """Agent 2: the core association and each tool component, citing the PubMed search status item."""
    value = {claim: {'category': category, 'rationale': {'text': 'No suitable external evidence was retrieved.',
                                                         'evidence_ids': ['P1']}} for claim in ASSESSED}
    value['evidence_gaps'] = {'text': 'No publications or trials were retrieved for this pair.', 'evidence_ids': ['P1']}
    return value


class FakeModel:
    model_id = 'fake-test-model'

    def __init__(self, fail_once=False, always_invalid=False):
        self.fail_once, self.always_invalid = fail_once, always_invalid
        self.calls = []

    def generate(self, prompt, **kwargs):
        role = prompt.split('\nRole: ')[1].split('\n')[0]
        self.calls.append(role)
        if role == 'signal_analyst':
            value = analysis()
            if self.always_invalid or (self.fail_once and self.calls.count(role) == 1):
                value['statistical_signal']['evidence_ids'] = ['E999']
        elif role == 'external_evidence_researcher':
            value = evaluations()
        else:
            raise AssertionError('Unexpected extra LLM role: ' + role)
        return json.dumps(value)


class External:
    def retrieve(self, candidate, **kwargs):
        return {'literature_evidence': {'status': 'NO_RESULTS'}, 'clinical_trial_evidence': {'status': 'NO_RESULTS'}}


class Stage3Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = ResearchMemory(Path(self.tmp.name) / 'memory.duckdb')
        self.options = {'checkpoint_path': Path(self.tmp.name) / 'checkpoints.sqlite3'}

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def run_workflow(self, model=None, **kwargs):
        e = entry()
        return run_agent(e, model or FakeModel(), self.memory, **self.options, **kwargs)

    def test_two_agents_run_in_sequence(self):
        model = FakeModel()
        result = self.run_workflow(model, external_client=External())
        self.assertEqual(result['status'], 'AWAITING_REVIEW')
        self.assertEqual(model.calls, ['signal_analyst', 'external_evidence_researcher'])
        self.assertEqual(result['evaluation_summary']['core_association']['category'], 'NOT_FOUND')
        self.assertEqual(result['evaluation_summary']['counts']['NOT_FOUND'], 6)
        self.assertTrue(result['validation']['schema_valid'])
        self.assertNotIn('supervisor', model.calls)

    def test_one_bounded_revision(self):
        model = FakeModel(fail_once=True)
        result = self.run_workflow(model)
        self.assertEqual(result['status'], 'AWAITING_REVIEW')
        self.assertEqual(model.calls.count('signal_analyst'), 2)  # one targeted retry
        self.assertEqual(result['execution_metadata']['agent_attempts']['signal_analyst'], 2)

        class BrokenAnalyst(FakeModel):
            def generate(self, prompt, **kwargs):
                value = json.loads(super().generate(prompt, **kwargs))
                if self.calls[-1] == 'signal_analyst':
                    value['unexpected'] = True
                return json.dumps(value)
        failing = self.run_workflow(BrokenAnalyst())
        self.assertEqual(failing['status'], 'FAILED')  # Agent 1 produced no usable output
        self.assertEqual(failing['execution_metadata']['agent_attempts']['signal_analyst'], 2)
        with self.assertRaises(ValueError):
            self.memory.review(failing['investigation_id'], 'researcher', True, 'Approve')

    def test_expert_review_controls_memory(self):
        result = self.run_workflow()
        self.assertEqual(result['status'], 'AWAITING_REVIEW')
        self.assertEqual(self.memory.retrieve(entry()['candidate_signal']), [])
        self.memory.review(result['investigation_id'], 'researcher', True, 'Reviewed with limitations.')
        history = self.memory.retrieve(entry()['candidate_signal'])
        self.assertEqual(len(history), 1)
        self.assertIn('Case count (reports with drug and reaction) = 12',
                      [x['statement'] for x in history[0]['approved_source_excerpts']])
        self.memory.review(result['investigation_id'], 'researcher', False, 'Revoke pending further review.')
        self.assertEqual(self.memory.retrieve(entry()['candidate_signal']), [])

    def test_resume_model_failure_reuses_completed_branch(self):
        class InterruptedModel(FakeModel):
            failed = False
            def generate(self, prompt, **kwargs):
                if '\nRole: external_evidence_researcher\n' in prompt and not self.failed:
                    self.failed = True
                    raise RuntimeError('Temporary model outage')
                return super().generate(prompt, **kwargs)
        model = InterruptedModel()
        with self.assertRaises(RuntimeError):
            self.run_workflow(model, thread_id='retry-thread', external_client=External())
        result = run_agent(None, model, self.memory, resume=True, thread_id='retry-thread', external_client=External(),
                           **self.options)
        self.assertEqual(result['status'], 'AWAITING_REVIEW')
        self.assertEqual(model.calls.count('signal_analyst'), 1)

    def test_schema_and_numeric_fidelity(self):
        catalog = build_catalog({'current': entry()})
        data = analysis()
        data['temporal'] = {'text': 'There were 12 reports.', 'evidence_ids': ['E1']}
        validate(data, catalog, SignalAnalysis)
        for bad in (['E999'], [], 'E1'):
            data['temporal']['evidence_ids'] = bad
            with self.assertRaises(ValueError):
                validate(data, catalog, SignalAnalysis)
        data = analysis()
        data['temporal']['text'] = 'There were 999 reports.'
        with self.assertRaises(ValueError):
            validate(data, catalog, SignalAnalysis)
        with self.assertRaises(ValueError):
            resolve({'items': [1]}, '/items/-1')
        with self.assertRaises(ValueError):
            validate({**analysis(), 'unexpected': True}, catalog, SignalAnalysis)

    def test_cli_run_and_review(self):
        from unittest.mock import patch
        from signal_agent.stage3_agent.__main__ import main
        # CLI owns a separate connection; close this test's writer before invoking it.
        self.memory.close()
        root = Path(self.tmp.name)
        audit, output = root / 'audit.json', root / 'out.json'
        audit.write_text(json.dumps([entry()]))
        common = ['--memory', str(root / 'cli.duckdb'), '--checkpoints', str(root / 'cli.sqlite3')]
        with patch('signal_agent.stage3_agent.llm_client.create_clients', return_value=FakeModel()):
            with patch('sys.argv', ['stage3', '--audit', str(audit), '--output', str(output), *common]):
                self.assertEqual(main(), 0)
        investigation = json.loads(output.read_text())[0]['investigation_id']
        with patch('sys.argv', ['stage3', '--review', str(investigation), '--reviewer', 'expert', '--approve',
                                '--correction', 'Reviewed.', *common]):
            self.assertEqual(main(), 0)
        self.memory = ResearchMemory(root / 'memory.duckdb')

    def test_model_routing_adapter(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from signal_agent.stage3_agent.llm_client import LiteLLMClient, create_clients
        clients = create_clients('provider/shared', {'signal_analyst': 'provider/analyst'})
        self.assertIsNot(clients['external_evidence_researcher'], clients['signal_analyst'])
        self.assertEqual(clients['signal_analyst'].model_id, 'provider/analyst')
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='test reply'))])
        with patch.dict('sys.modules', {'litellm': SimpleNamespace(completion=lambda **kwargs: response)}):
            self.assertEqual(LiteLLMClient('provider/model').generate('prompt'), 'test reply')


class CacheTests(unittest.TestCase):
    def args(self, **overrides):
        from types import SimpleNamespace
        values = dict(model='openai/gpt-6-luna', role_model=[], mode='batch', request='Investigate this signal',
                      max_revisions=1, no_external=False, external_evidence=True, external_limit=5, pubmed_only=False,
                      publication_cutoff=None)
        return SimpleNamespace(**{**values, **overrides})

    def test_key_changes_with_evidence_model_or_settings_and_results_round_trip(self):
        from signal_agent.stage3_agent.__main__ import cache_key, read_cache, write_cache
        signal = entry()
        key = cache_key(signal, self.args())
        self.assertEqual(key, cache_key(entry(), self.args()))  # same signal and settings: same key
        changed = entry()
        changed['candidate_signal']['ror'] = 99.0
        self.assertNotEqual(key, cache_key(changed, self.args()))
        self.assertNotEqual(key, cache_key(signal, self.args(model='ollama_chat/qwen3.5:9b')))
        self.assertNotEqual(key, cache_key(signal, self.args(external_limit=10)))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(read_cache(Path(tmp), key))
            write_cache(Path(tmp), key, {'signal_id': 'S', 'validation_status': 'VALIDATED'})
            self.assertEqual(read_cache(Path(tmp), key)['signal_id'], 'S')


if __name__ == '__main__':
    unittest.main()
