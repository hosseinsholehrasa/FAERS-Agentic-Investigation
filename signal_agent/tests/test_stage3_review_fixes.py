import json
import tempfile
import unittest
from pathlib import Path

from signal_agent.stage3_agent.agent import run_agent
from signal_agent.stage3_agent.memory import ResearchMemory
from signal_agent.stage3_agent.evidence_catalog import build_catalog
from signal_agent.stage3_agent.schemas import EvidenceValidationError, SignalAnalysis, validate
from signal_agent.stage3_agent.terminology import expanded_pubmed_query
from signal_agent.tests.test_stage3 import FakeModel, External, analysis, entry


class ReviewFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = ResearchMemory(Path(self.tmp.name) / 'memory.duckdb')
        self.options = {'checkpoint_path': Path(self.tmp.name) / 'checkpoints.sqlite3'}

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def run_model(self, model, **kwargs):
        return run_agent(entry(), model, self.memory, **self.options, **kwargs)

    def test_each_specialist_repairs_its_own_output(self):
        class BadOnce(FakeModel):
            def generate(self, prompt, **kwargs):
                value = json.loads(super().generate(prompt, **kwargs))
                role = self.calls[-1]
                if self.calls.count(role) == 1:
                    value['unexpected'] = 'invalid specialist output'
                return json.dumps(value)
        class CountingExternal(External):
            calls = 0
            def retrieve(self, *args, **kwargs):
                self.calls += 1
                return super().retrieve(*args, **kwargs)
        model, external = BadOnce(), CountingExternal()
        result = self.run_model(model, external_client=external)
        self.assertEqual(result['status'], 'AWAITING_REVIEW')
        self.assertEqual(result['execution_metadata']['agent_attempts'], {
            'signal_analyst': 2, 'external_evidence_researcher': 2})
        self.assertEqual(external.calls, 1)

    def test_exhausted_analyst_fails_the_investigation(self):
        class BadSpecialist(FakeModel):
            def generate(self, prompt, **kwargs):
                value = json.loads(super().generate(prompt, **kwargs))
                if self.calls[-1] == 'signal_analyst':
                    value['unexpected'] = True
                return json.dumps(value)
        model = BadSpecialist()
        result = self.run_model(model)
        # Agent 1 produced nothing usable: the investigation fails, and Agent 2 can only record NOT_EVALUABLE.
        self.assertEqual((result['status'], result['validation_status']), ('FAILED', 'FAILED'))
        self.assertEqual(result['completeness'], 'PARTIAL')
        self.assertIn('signal_analysis', result['validation']['missing_evidence_sections'])
        self.assertEqual(model.calls.count('signal_analyst'), 2)
        self.assertEqual(result['validation']['specialist_status']['signal_analyst'], 'UNAVAILABLE')

    def test_truncation_and_usage_are_distinct_from_validation_errors(self):
        class Truncated(FakeModel):
            def generate_detailed(self, prompt, **kwargs):
                raw = super().generate(prompt)
                is_synthesis = self.calls[-1] == 'external_evidence_researcher'
                return {'text': '{' if is_synthesis else raw, 'prompt_tokens': 50, 'completion_tokens': 10,
                        'finish_reason': 'length' if is_synthesis else 'stop', 'elapsed_seconds': 0.1,
                        'schema_constrained': True, 'structured_output_mode': 'json_schema'}
        result = self.run_model(Truncated(), external_client=External())
        self.assertEqual(result['execution_metadata']['truncated_outputs'], 2)
        self.assertEqual(result['execution_metadata']['prompt_tokens'], 150)
        self.assertEqual(result['execution_metadata']['completion_tokens'], 30)
        self.assertEqual(result['trace'][-1]['output_status'], 'OUTPUT_TRUNCATED')

    def test_validation_reports_schema_and_numbers_separately(self):
        data = analysis()
        data['temporal'] = {'text': 'There were 999 reports.', 'evidence_ids': ['E1']}
        with self.assertRaises(EvidenceValidationError) as caught:
            validate(data, build_catalog({'current': entry()}), SignalAnalysis)
        report = caught.exception.report
        self.assertTrue(report['schema_valid'])
        self.assertTrue(report['evidence_ids_valid'])
        self.assertFalse(report['numeric_claims_valid'])

    def test_controlled_query_records_brands_related_terms_and_provenance(self):
        query, provenance = expanded_pubmed_query('CILTACABTAGENE AUTOLEUCEL', 'HEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS')
        self.assertIn('"CARVYKTI"[Title/Abstract]', query)
        self.assertIn('"HLH"[Title/Abstract]', query)
        self.assertIn('"macrophage activation syndrome"[Title/Abstract]', query)
        self.assertIn('related_clinical_concept', json.dumps(provenance))
        self.assertEqual((query, provenance), expanded_pubmed_query('CILTACABTAGENE AUTOLEUCEL', 'HEMOPHAGOCYTIC LYMPHOHISTIOCYTOSIS'))

    def test_source_identity_is_not_just_any_matching_scalar(self):
        data = analysis()
        catalog = build_catalog({'current': entry(), 'literature_evidence': {'status': 'RETRIEVED', 'articles': [
            {'pmid': '12', 'title': 'T', 'abstract': 'An abstract.'}]}})
        data['temporal'] = {'text': 'PMID 12 warrants review.', 'evidence_ids': ['E1']}  # E1 also states 12
        pmid_item = next(i['id'] for i in catalog if i.get('record') == 'PMID 12')
        # E1's "12" does not count as the source: Python attaches the article's own item, marked as auto-cited.
        interpretation = validate(data, catalog, SignalAnalysis)['temporal']
        self.assertEqual(interpretation['auto_cited_ids'], [pmid_item])
        data['temporal'] = {'text': 'PMID 99 warrants review.', 'evidence_ids': ['E1']}  # not retrieved
        with self.assertRaises(EvidenceValidationError) as caught:
            validate(data, catalog, SignalAnalysis)
        self.assertFalse(caught.exception.report['source_attribution_valid'])

    def test_pilot_selection_is_deterministic_and_preserves_full_entries(self):
        from signal_agent.stage3_agent.pilot import select_pilot
        entries = [entry('DRUG' + str(i), 'EVENT' + str(i)) for i in range(12)]
        for i, item in enumerate(entries):
            item['candidate_signal']['a'] = i + 1
            item['evidence_profile']['known_safety']['status'] = 'EXACT' if i % 2 else 'NOT_IDENTIFIED'
        selected, manifest = select_pilot(entries, 10)
        self.assertEqual(len(selected), 10)
        self.assertEqual((selected, manifest), select_pilot(list(reversed(entries)), 10))
        self.assertEqual({s['evidence_profile']['known_safety']['status'] for s in selected}, {'EXACT', 'NOT_IDENTIFIED'})
        self.assertTrue(all(item in entries for item in selected))


if __name__ == '__main__':
    unittest.main()
