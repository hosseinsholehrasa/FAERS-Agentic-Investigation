"""Evidence IDs and statement-level validation for the two-agent design: Agent 1 writes one integrated finding
per signal, Agent 2 assesses its core association and each tool component against external evidence."""
import json
import tempfile
import unittest
from pathlib import Path

from signal_agent.stage3_agent.agent import run_agent
from signal_agent.stage3_agent.evidence_catalog import build_catalog, for_role, signal_facts
from signal_agent.stage3_agent.memory import ResearchMemory
from signal_agent.stage3_agent.schemas import (ASSESSED, COMPONENTS, EVALUATION_CATEGORIES, TOOLS, EvidenceValidationError,
                                               ExternalAnalysis, RepairResponse, SignalAnalysis, merge_repair,
                                               permitted_evaluations, restrict_categories, trim_citations,
                                               validate_findings)
from signal_agent.tests.test_stage3 import External, FakeModel, entry

P = '/current/evidence_profile'
CATALOG = [
    {'id': 'E1', 'statement': 'Case count = 12', 'values': [12], 'paths': [f'{P}/statistical_signal/a']},
    {'id': 'E2', 'statement': 'ROR = 5.73 (95% CI 3.28 to 10.01)', 'values': [5.7269, 3.278, 10.01], 'paths': [f'{P}/statistical_signal/ror']},
    {'id': 'E3', 'statement': 'EBGM05 = 2.52', 'values': [2.52], 'paths': [f'{P}/statistical_signal/ebgm05']},
    {'id': 'E4', 'statement': 'PRR = 5.73', 'values': [5.7256], 'paths': [f'{P}/statistical_signal/prr']},
    {'id': 'E5', 'statement': 'Death: 0.0886 of cases vs 0.2242 of non-cases (difference -0.1356, cases lower)',
     'values': [0.0886, 0.2242, -0.1356], 'paths': [f'{P}/patient_severity/seriousness/death_proportion']},
    {'id': 'E6', 'statement': 'Temporal trend: STABLE', 'values': [], 'paths': [f'{P}/temporal_evidence/trend']},
    {'id': 'E7', 'statement': 'Drug class: 2 of 2 evaluable classmates support the signal', 'values': [2, 2],
     'paths': [f'{P}/class_evidence/n_supporting']},
    {'id': 'E8', 'statement': 'Disease-context data status: OK', 'values': [], 'paths': [f'{P}/disease_context/data_status']},
    {'id': 'E9', 'statement': 'Co-medication data status: OK', 'values': [], 'paths': [f'{P}/comedication_dependency/data_status']},
    {'id': 'E10', 'statement': 'FDA label match for the reaction term: EXACT', 'values': [], 'paths': [f'{P}/known_safety/status'],
     'topic': 'label_status'},
    {'id': 'P1', 'statement': 'PubMed search: RETRIEVED, 1 results', 'values': [1], 'paths': []},
    {'id': 'P2', 'statement': 'PMID 7: "Short title"', 'values': ['7'], 'paths': [], 'record': 'PMID 7'},
    {'id': 'P3', 'statement': 'PMID 7 abstract: "Event R occurred in 30% of treated patients."', 'values': [],
     'paths': [], 'record': 'PMID 7', 'evidential': True, 'can_support': True},
    {'id': 'C1', 'statement': 'NCT00000001: "A trial"; results posted: yes', 'values': ['NCT00000001'], 'paths': [],
     'record': 'NCT00000001'},
]
OWN = {'statistical_signal': 'E1', 'integrated_interpretation': 'E1', 'temporal': 'E6', 'drug_class': 'E7', 'disease_context': 'E8', 'comedication': 'E9', 'severity': 'E5', 'known_safety': 'E10'}
ANALYST = [i for i in CATALOG if i['id'][0] == 'E']
RESEARCHER = CATALOG  # Agent 2 sees the E items too, so restated FAERS numbers are checkable


def good(text='There were 12 reports.', ids=('E1',)):
    return {'text': text, 'evidence_ids': list(ids)}


def bad(ids=('E1',)):
    return {'text': 'There were 999 reports.', 'evidence_ids': list(ids)}


def analysis(**overrides):
    value = {c: good(ids=[OWN[c], 'E1'] if OWN[c] != 'E1' else ['E1']) for c in COMPONENTS}
    value.update(overrides)
    return value


def evaluation(category='NOT_FOUND', text='No relevant external evidence.', ids=('P1',)):
    return {'category': category, 'rationale': good(text, ids)}


def evaluations(**overrides):
    value = {claim: evaluation() for claim in ASSESSED}
    value['evidence_gaps'] = good('No trial compares the specific claims.', ['P1'])
    value.update(overrides)
    return value


class SelectiveRetention(unittest.TestCase):
    def test_valid_findings_survive_invalid_ones(self):
        out = validate_findings(analysis(temporal=bad(['E6', 'E1'])), ANALYST, SignalAnalysis)
        self.assertEqual([r['finding_path'] for r in out['rejected']], ['/temporal'])
        self.assertEqual(out['rejected'][0]['error_code'], 'UNCITED_NUMBER')
        self.assertIsNone(out['accepted']['temporal'])
        self.assertEqual(out['accepted']['severity'], out['submitted']['severity'])
        self.assertEqual(out['section_status']['temporal'], 'FAILED')
        self.assertEqual(out['section_status']['severity'], 'VALIDATED')
        self.assertFalse(out['report']['numeric_claims_valid'])  # describes the whole submitted answer
        self.assertEqual(out['counts']['total_findings'], len(COMPONENTS))

    def test_exactly_one_finding_per_tool(self):
        with self.assertRaises(EvidenceValidationError):
            validate_findings({k: v for k, v in analysis().items() if k != 'severity'}, ANALYST, SignalAnalysis)
        with self.assertRaises(EvidenceValidationError):
            validate_findings(analysis(severity=[good(), good()]), ANALYST, SignalAnalysis)

    def test_agents_see_only_their_evidence(self):
        out = validate_findings(analysis(temporal=good('Event R was reported.', ['E6', 'P3'])), ANALYST, SignalAnalysis)
        self.assertEqual(out['rejected'][0]['error_codes'][0], 'UNKNOWN_EVIDENCE_ID')  # P items are not Agent 1's
        # Agent 2 may restate a FAERS number with its E item, but an E item never supports a claim.
        out = validate_findings(evaluations(temporal=evaluation('NOT_FOUND', 'FAERS reports 12 cases.', ['P1', 'E1'])),
                                RESEARCHER, ExternalAnalysis)
        self.assertEqual(out['rejected'], [])
        out = validate_findings(evaluations(temporal=evaluation('SUPPORTED', 'FAERS reports 12 cases.', ['E1'])),
                                RESEARCHER, ExternalAnalysis)
        self.assertEqual(out['rejected'][0]['error_code'], 'EXTERNAL_EVIDENCE_NOT_CITED')


class ToolScope(unittest.TestCase):
    def test_each_finding_cites_its_own_tool(self):
        out = validate_findings(analysis(temporal=good()), ANALYST, SignalAnalysis)  # statistics only
        self.assertEqual(out['rejected'][0]['error_code'], 'OUT_OF_SCOPE_EVIDENCE')
        self.assertIn('Tool 1 temporal', out['rejected'][0]['error_detail'])
        self.assertIn('(E6)', out['rejected'][0]['error_detail'])
        self.assertEqual(validate_findings(analysis(), ANALYST, SignalAnalysis)['rejected'], [])

    def test_a_tool_without_items_is_not_penalized(self):
        no_disease = [i for i in ANALYST if i['id'] != 'E8']
        self.assertEqual(validate_findings(analysis(disease_context=good()), no_disease, SignalAnalysis)['rejected'], [])

    def test_components_name_the_drugs_the_tool_reports(self):
        named = ANALYST + [
            {'id': 'E11', 'statement': 'Classmate BORTEZOMIB: 1597 cases, ROR lower CI 3.92, SUPPORTED', 'values': [1597, 3.92],
             'paths': [f'{P}/class_evidence/classmates/0/case_count']},
            {'id': 'E12', 'statement': 'Co-drug DEXAMETHASONE: 563 cases (0.7588) vs 9741 non-cases (0.5931)', 'values': [563],
             'paths': [f'{P}/comedication_dependency/co_drugs/0/case_count']}]
        vague = analysis(drug_class=good('Class-level support is present.', ['E7']),
                         comedication=good('Co-medications are common in cases.', ['E9']))
        out = validate_findings(vague, named, SignalAnalysis)
        self.assertEqual(sorted((r['finding_path'], r['error_code']) for r in out['rejected']),
                         [('/comedication', 'NOT_SPECIFIC'), ('/drug_class', 'NOT_SPECIFIC')])
        self.assertIn('BORTEZOMIB', next(r for r in out['rejected'] if r['finding_path'] == '/drug_class')['error_detail'])
        specific = analysis(drug_class=good('Bortezomib had 1597 cases (ROR lower CI 3.92).', ['E7', 'E11']),
                            comedication=good('Dexamethasone appeared in 563 cases.', ['E9', 'E12']))
        self.assertEqual(validate_findings(specific, named, SignalAnalysis)['rejected'], [])


class AutoCitation(unittest.TestCase):
    def test_a_number_stated_by_one_item_is_cited_and_marked(self):
        out = validate_findings(analysis(temporal=good('ROR 5.73 with EBGM05 2.52 and a case count of 12.', ['E6', 'E2'])),
                                ANALYST, SignalAnalysis)
        self.assertEqual(out['rejected'], [])
        finding = out['accepted']['temporal']
        self.assertEqual(finding['evidence_ids'], ['E6', 'E2', 'E3', 'E1'])
        self.assertEqual(finding['auto_cited_ids'], ['E3', 'E1'])

    def test_an_ambiguous_number_is_not_guessed(self):
        out = validate_findings(analysis(temporal=good('A disproportionality of 5.73.', ['E6'])), ANALYST, SignalAnalysis)
        self.assertIn('5.73 (matches E2, E4)', out['rejected'][0]['error_detail'])

    def test_model_cannot_claim_auto_citation(self):
        out = validate_findings(analysis(temporal={**good(ids=['E6', 'E1']), 'auto_cited_ids': ['E1']}), ANALYST, SignalAnalysis)
        self.assertEqual(out['accepted']['temporal']['auto_cited_ids'], [])

    def test_mentioned_ids_are_cited(self):
        out = validate_findings(analysis(temporal=good('Trend E6; statistics E2-E3 agree.', ['E1'])), ANALYST, SignalAnalysis)
        self.assertEqual(out['accepted']['temporal']['auto_cited_ids'], ['E6', 'E2', 'E3'])
        out = validate_findings(analysis(temporal=good('Trend E6 and E99.', ['E1'])), ANALYST, SignalAnalysis)
        self.assertIn('E99', out['rejected'][0]['error_detail'])


class Evaluations(unittest.TestCase):
    def codes(self, value, catalog=RESEARCHER, facts=None):
        out = validate_findings(evaluations(drug_class=value), catalog, ExternalAnalysis, facts)
        return [r['error_code'] for r in out['rejected']], out

    def test_support_needs_an_evidential_item(self):
        codes, out = self.codes(evaluation('SUPPORTED', 'A trial of the drug exists.', ['C1']))  # no reaction row
        self.assertEqual(codes, ['EXTERNAL_EVIDENCE_NOT_CITED'])
        self.assertIn('available: P3', out['rejected'][0]['error_detail'])
        self.assertEqual(self.codes(evaluation('SUPPORTED', 'PMID 7 reports event R in 30% of patients.', ['P3']))[0], [])

    def test_contradiction_is_not_a_category(self):
        self.assertNotIn('CONTRADICTED', EVALUATION_CATEGORIES)
        with self.assertRaises(EvidenceValidationError):  # the schema rejects it
            validate_findings(evaluations(drug_class=evaluation('CONTRADICTED', 'Rates were equal.', ['P3'])),
                              RESEARCHER, ExternalAnalysis)

    def test_comedication_support_must_name_a_co_drug(self):
        co_drug = {'id': 'E11', 'statement': 'Co-drug DEXAMETHASONE: 8 of 12 cases', 'values': [8, 12],
                   'paths': [f'{P}/comedication_dependency/top_codrugs/0']}
        catalog = RESEARCHER + [co_drug]
        out = validate_findings(evaluations(comedication=evaluation('SUPPORTED', 'PMID 7 reports event R.', ['P3'])),
                                catalog, ExternalAnalysis)
        self.assertEqual([r['error_code'] for r in out['rejected']], ['NOT_COMPONENT_SPECIFIC'])
        named = {**RESEARCHER[12], 'id': 'P5', 'statement': 'PMID 7 abstract: "Event R occurred with dexamethasone alone."'}
        out = validate_findings(evaluations(comedication=evaluation('SUPPORTED', 'PMID 7 reports event R.', ['P5'])),
                                catalog + [named], ExternalAnalysis)
        self.assertEqual(out['rejected'], [])

    def test_support_needs_a_relevant_item(self):
        for ids in (['P1'], ['P2']):  # the search count and an article title do not name the reaction
            self.assertEqual(self.codes(evaluation('SUPPORTED', 'One article was found.', ids))[0],
                             ['EXTERNAL_EVIDENCE_NOT_CITED'])

    def test_not_evaluable_needs_a_retrieved_record(self):
        self.assertEqual(self.codes(evaluation('NOT_EVALUABLE', 'The search found one article.', ['P1']))[0],
                         ['EXTERNAL_EVIDENCE_NOT_CITED'])  # the search count is not a record
        self.assertEqual(self.codes(evaluation('NOT_EVALUABLE', 'PMID 7 does not address the claim.', ['P2']))[0], [])

    def test_not_found_is_always_allowed_and_required_without_records(self):
        self.assertEqual(self.codes(evaluation())[0], [])
        searched = [{'id': 'P1', 'statement': 'PubMed search: NO_RESULTS', 'values': [], 'paths': []}]
        for category in ('SUPPORTED', 'NOT_EVALUABLE'):
            self.assertEqual(self.codes(evaluation(category), searched)[0], ['NOT_FOUND_REQUIRED'])

    def test_unvalidated_finding_must_be_not_evaluable(self):
        codes, _ = self.codes(evaluation('SUPPORTED', 'PMID 7 reports event R.', ['P3']),
                              facts={'unvalidated_findings': ['drug_class']})
        self.assertEqual(codes, ['NOT_EVALUABLE_REQUIRED'])

    def test_permitted_categories_follow_retrieved_records(self):
        self.assertEqual(permitted_evaluations([CATALOG[10]]), ['NOT_FOUND'])
        self.assertEqual(permitted_evaluations([i for i in RESEARCHER if i['id'] != 'P3']), ['NOT_EVALUABLE', 'NOT_FOUND'])
        self.assertEqual(permitted_evaluations(RESEARCHER), list(EVALUATION_CATEGORIES))
        for model in (ExternalAnalysis, RepairResponse):
            schema = restrict_categories(model.model_json_schema(), ['NOT_EVALUABLE'])
            self.assertEqual(schema['$defs']['Evaluation']['properties']['category']['enum'], ['NOT_EVALUABLE'])

    def test_agent2_may_cite_only_external_items(self):
        for model in (ExternalAnalysis, RepairResponse):
            schema = restrict_categories(model.model_json_schema(), ['NOT_EVALUABLE'], ['P1', 'C1'])
            self.assertEqual(schema['$defs']['Finding']['properties']['evidence_ids']['items']['enum'], ['P1', 'C1'])

    def test_restated_faers_numbers_are_matched_to_e_items(self):
        # 5.73 is stated by both E2 (ROR) and E4 (PRR): Agent 2 only repeats the assessed claim.
        codes, out = self.codes(evaluation('NOT_FOUND', 'The FAERS ROR of 5.73 is not tested by any record.', ['P1']))
        self.assertEqual(codes, [])
        self.assertEqual(out['submitted']['drug_class']['rationale']['auto_cited_ids'], ['E2'])
        bad_ = validate_findings(analysis(temporal=good('The ROR was 5.73.', ['E6'])), ANALYST, SignalAnalysis)
        self.assertEqual(bad_['rejected'][0]['error_code'], 'UNCITED_NUMBER')  # Agent 1 must still say which

    def test_over_citation_is_trimmed(self):
        data = evaluations(drug_class=evaluation('NOT_FOUND', 'Nothing relevant.', ['P1'] * 3 + ['C1'] * 7))
        out = validate_findings(data, RESEARCHER, ExternalAnalysis)
        self.assertEqual(out['counts']['truncated_citations'], 2)
        self.assertEqual(trim_citations({'findings': [{'finding': {'rationale': {'evidence_ids': list('abcdefghij')}}}]}), 2)

    def test_named_record_is_cited_automatically(self):
        codes, out = self.codes(evaluation('NOT_EVALUABLE', 'Trial NCT00000001 and PMID 7 lack comparisons.', ['P1']))
        self.assertEqual(codes, [])
        self.assertEqual(out['submitted']['drug_class']['rationale']['auto_cited_ids'], ['C1', 'P2'])
        codes, _ = self.codes(evaluation('NOT_FOUND', 'Trial NCT09999999 was not retrieved.', ['P1']))
        self.assertEqual(codes, ['UNCITED_IDENTIFIER'])


class Catalog(unittest.TestCase):
    def test_items_are_stable_and_traceable(self):
        e = entry()
        e['evidence_profile']['patient_severity'] = {'seriousness': {'death_proportion': 0.0886},
                                                     'noncase_seriousness': {'death_proportion': 0.2242},
                                                     'severity_differences': {'death_prevalence_difference': -0.1356}}
        source = {'current': e, 'literature_evidence': {'status': 'RETRIEVED', 'articles': [
            {'pmid': '7', 'title': 'Drug safety', 'abstract': 'A.', 'relevant_sentences': ['Event occurred in 30%.']}]}}
        items = build_catalog(source)
        self.assertEqual(items, build_catalog(source))
        death = next(i for i in items if i['statement'].startswith('Death'))
        self.assertIn('cases lower', death['statement'])  # the comparison is computed by Python
        self.assertEqual(death['paths'][0], '/current/evidence_profile/patient_severity/seriousness/death_proportion')
        self.assertEqual([i['id'] for i in items if i['id'][0] == 'P'], ['P1', 'P2', 'P3'])
        self.assertTrue(all(i['id'][0] == 'E' for i in for_role(items, 'signal_analyst')))
        self.assertEqual({i['id'][0] for i in for_role(items, 'external_evidence_researcher')}, {'E', 'P'})
        self.assertTrue(next(i for i in items if i['id'] == 'P3')['evidential'])


class EvidenceStrength(unittest.TestCase):
    def pubmed(self, title, sentence):
        source = {'current': entry(), 'literature_evidence': {'status': 'RETRIEVED', 'articles': [
            {'pmid': '7', 'title': title, 'abstract': 'Text.', 'relevant_sentences': [sentence]}]}}
        return next(i for i in build_catalog(source) if 'abstract:' in i['statement'])

    def test_pubmed_sentences_must_name_the_reaction_in_an_article_about_the_drug(self):
        self.assertTrue(self.pubmed('Drug in myeloma', 'Event occurred in 30% of patients.').get('can_support'))
        drug_only = self.pubmed('Drug in myeloma', 'Drug was given weekly.')
        self.assertFalse(drug_only.get('evidential', False))
        self.assertIn('does not name the reaction', drug_only['statement'])
        other_drug = self.pubmed('Another agent', 'Event occurred in 30% of patients.')
        self.assertFalse(other_drug.get('evidential', False))
        self.assertIn('does not name the drug', other_drug['statement'])

    def row(self, *arms):
        groups = [{'id': g, 'title': title} for g, title, _, _ in arms]
        stats = [{'groupId': g, 'numAffected': a, 'numAtRisk': n} for g, _, a, n in arms]
        study = {'nct_id': 'NCT00000009', 'title': 't', 'interventions': [{'name': 'Drug'}],
                 'reaction_event_rows': {'seriousEvents': [0], 'otherEvents': []},
                 'adverse_events': {'eventGroups': groups, 'seriousEvents': [{'term': 'Event', 'stats': stats}]}}
        items = build_catalog({'current': entry(), 'clinical_trial_evidence': {'status': 'RETRIEVED', 'studies': [study]}})
        return next(i for i in items if 'adverse event' in i['statement'])

    def test_trial_rows_compare_drug_and_comparator_arms(self):
        higher = self.row(('A', 'Drug arm', 20, 100), ('B', 'Placebo', 5, 100))
        self.assertEqual((higher['topic'], higher.get('can_support')), ('HIGHER_IN_DRUG_ARMS', True))
        self.assertIn('drug arms 20 of 100 (20.0%) vs comparator arms 5 of 100 (5.0%)', higher['statement'])
        equal = self.row(('A', 'Drug arm', 20, 371), ('B', 'Standard therapy', 20, 371))  # equal rates in both arms
        self.assertEqual((equal['topic'], equal.get('can_support')), ('NOT_HIGHER_IN_DRUG_ARMS', None))
        zero = self.row(('A', 'Drug arm', 0, 347), ('B', 'Standard therapy', 3, 350))  # zero cases with the drug
        self.assertEqual((zero['topic'], zero.get('can_support')), ('NO_EVENTS_IN_DRUG_ARMS', None))
        single = self.row(('A', 'Drug arm', 2, 70))
        self.assertEqual((single['topic'], single.get('evidential'), single.get('can_support')),
                         ('NO_COMPARATOR', True, None))  # a reported event, not an association
        none = self.row(('A', 'Drug arm', 0, 50), ('B', 'Placebo', 0, 50))
        self.assertEqual((none['topic'], none.get('can_support')), ('NO_EVENTS', None))

    def test_categories_follow_what_the_evidence_can_show(self):
        single = self.row(('A', 'Drug arm', 2, 70))
        trial = [{'id': 'C1', 'statement': 'NCT00000009: "t"', 'values': [], 'paths': [], 'record': 'NCT00000009'},
                 {**single, 'id': 'C2'}, {'id': 'P1', 'statement': 'PubMed search: NO_RESULTS', 'values': [], 'paths': []}]
        self.assertEqual(permitted_evaluations(trial), ['SUPPORTED', 'NOT_EVALUABLE', 'NOT_FOUND'])  # reported, no comparison
        out = validate_findings(evaluations(drug_class=evaluation('NOT_EVALUABLE', 'The trial has no comparator.', ['C2'])),
                                trial, ExternalAnalysis)
        self.assertEqual(out['rejected'], [])


class RepairMerge(unittest.TestCase):
    def outcome(self):
        return validate_findings(analysis(temporal=bad(['E6']), severity=bad(['E5'])), ANALYST, SignalAnalysis)

    def test_rejected_findings_are_repaired_by_path(self):
        merged, _ = merge_repair(self.outcome(), {'findings': [{'finding_path': '/temporal', 'finding': good(ids=['E6', 'E1'])},
                                                               {'finding_path': '/drug_class', 'finding': bad()}]},  # accepted: untouched
                                 SignalAnalysis)
        again = validate_findings(merged, ANALYST, SignalAnalysis)
        self.assertEqual([r['finding_path'] for r in again['rejected']], ['/severity'])
        self.assertEqual({k: merged['drug_class'][k] for k in ('text', 'evidence_ids')}, analysis()['drug_class'])

    def test_malformed_repair_is_skipped_and_the_rest_merged(self):
        merged, skipped = merge_repair(self.outcome(), {'findings': [
            {'finding_path': '/temporal', 'finding': {'text': 'No evidence IDs'}},
            {'finding_path': '/severity', 'finding': good(ids=['E5', 'E1'])}]}, SignalAnalysis)
        self.assertEqual([s['finding_path'] for s in skipped], ['/temporal'])
        self.assertEqual([r['finding_path'] for r in validate_findings(merged, ANALYST, SignalAnalysis)['rejected']], ['/temporal'])


class Workflow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = ResearchMemory(Path(self.tmp.name) / 'memory.duckdb')

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def run_with(self, model):
        return run_agent(entry(), model, self.memory, checkpoint_path=Path(self.tmp.name) / 'c.sqlite3',
                         external_client=External())

    def model(self, role, first, repair):
        class Model(FakeModel):
            prompts = []

            def generate(self, prompt, **kwargs):
                self.prompts.append(prompt)
                value = json.loads(super().generate(prompt, **kwargs))
                if self.calls[-1] != role:
                    return json.dumps(value)
                if 'Targeted revision' in prompt:
                    return json.dumps(repair)
                value.update(first)
                return json.dumps(value)
        return Model()

    def test_prompts_list_evidence_not_json(self):
        model = self.model('signal_analyst', {}, {})
        self.run_with(model)
        self.assertIn('\nE1: Case count (reports with drug and reaction) = 12', model.prompts[0])
        self.assertNotIn('evidence_profile', model.prompts[0].split('Evidence:')[1])
        researcher = model.prompts[1]
        self.assertIn('"integrated_finding"', researcher)  # Agent 2 assesses Agent 1's integrated finding
        self.assertIn('Permitted evaluation categories', researcher)
        self.assertEqual(len(model.prompts), 2)  # two agents only

    def test_repaired_finding_is_merged_and_accepted_ones_kept(self):
        model = self.model('signal_analyst', {'temporal': bad()},
                           {'findings': [{'finding_path': '/temporal', 'finding': good('There were 12 case reports in total.')}]})
        result = self.run_with(model)
        retry = [p for p in model.prompts if 'Targeted revision' in p]
        self.assertEqual(len(retry), 1)
        self.assertIn('/temporal', retry[0].split('Rejected items:')[1])
        accepted = result['agent_results']['signal_analysis']
        self.assertEqual(accepted['temporal']['text'], 'There were 12 case reports in total.')
        self.assertEqual(accepted['drug_class']['evidence'][0]['statement'], 'Case count (reports with drug and reaction) = 12')
        self.assertEqual((result['validation_status'], result['completeness']), ('VALIDATED', 'COMPLETE'))

    def test_unvalidated_finding_is_not_evaluated(self):
        model = self.model('signal_analyst', {'temporal': bad()}, {'findings': [{'finding_path': '/temporal', 'finding': None}]})
        result = self.run_with(model)
        self.assertEqual((result['validation_status'], result['completeness']), ('VALIDATED', 'PARTIAL'))
        self.assertEqual(result['validation']['rejected_findings_detail'][0]['finding_path'], '/signal_analysis/temporal')
        researcher = [p for p in model.prompts if '\nRole: external_evidence_researcher\n' in p][0]
        self.assertIn('NOT VALIDATED: assess as NOT_EVALUABLE', researcher)
        self.assertNotIn('999', researcher.split('Accepted agent results')[1])  # Agent 2 never sees the rejected claim
        self.assertIsNone(result['evaluation_summary']['tools']['temporal']['claim'])

    def test_evaluation_failures_are_counted_as_not_validated(self):
        model = self.model('external_evidence_researcher', {'temporal': evaluation('SUPPORTED')},
                           {'findings': [{'finding_path': '/temporal', 'finding': None}]})
        result = self.run_with(model)
        summary = result['evaluation_summary']
        self.assertEqual(summary['tools']['temporal']['category'], 'NOT_VALIDATED')
        self.assertEqual((summary['counts']['NOT_VALIDATED'], summary['counts']['NOT_FOUND']), (1, 5))
        self.assertFalse(summary['any_supported_component'])

    def test_core_association_is_recorded_separately(self):
        model = self.model('external_evidence_researcher', {'core_association': evaluation('NOT_FOUND')}, {})
        result = self.run_with(model)
        summary = result['evaluation_summary']
        self.assertEqual(summary['core_association']['category'], 'NOT_FOUND')
        self.assertEqual(sum(summary['counts'].values()), 6)  # the six tool components only
        self.assertEqual(summary['evidence_gaps'], 'No publications or trials were retrieved for this pair.')

class Report(unittest.TestCase):
    def test_per_tool_table_and_signal_metric_are_computed_by_python(self):
        from signal_agent.stage3_agent.report import build
        with tempfile.TemporaryDirectory() as tmp:
            memory = ResearchMemory(Path(tmp) / 'memory.duckdb')
            try:
                result = run_agent(entry(), FakeModel(), memory, checkpoint_path=Path(tmp) / 'c.sqlite3',
                                   external_client=External())
            finally:
                memory.close()
            failed = {'signal_id': 'MYELOMA::X::Y', 'status': 'NOT_EVALUATED', 'error': 'boom'}
            (Path(tmp) / 'r.json').write_text(json.dumps([result, failed]))
            summary = build(Path(tmp) / 'out', [('m', Path(tmp) / 'r.json')])['m']
            self.assertEqual((summary['n'], summary['validated'], summary['not_evaluated']), (2, 1, 1))
            self.assertEqual(summary['per_tool']['temporal']['NOT_FOUND'], 1)  # one evaluated signal per row
            self.assertEqual(summary['totals']['NOT_FOUND'], 6)
            self.assertEqual(summary['core_association']['NOT_FOUND'], 1)
            self.assertEqual(summary['signal_levels']['NO_SUPPORTED_COMPONENTS'], 1)
            self.assertEqual(summary['supported_components_distribution'][0], 1)
            self.assertEqual(summary['corroborated_on_one_component'], 0)
            self.assertIsNone(summary['supported_among_assessable_pct'])  # nothing assessable
            out = Path(tmp) / 'out'
            self.assertEqual(len((out / 'claim_assessments.csv').read_text().strip().splitlines()), 1 + 2 * 7)
            html = (out / 'scientific_results.html').read_text()
            self.assertIn('Core drug-reaction association', html)
            self.assertIn('Tool components', html)


class Contradictions(unittest.TestCase):
    FACTS = {'drug': 'A', 'trend': 'STABLE', 'n_supporting': 2, 'n_evaluable': 2, 'label_status': 'EXACT',
             'broader_status': 'NONE_FOUND', 'other_drugs': ['B']}

    def detail(self, text):
        out = validate_findings(analysis(temporal=good(text + ' There were 12 reports.', ['E6', 'E1'])), ANALYST,
                                SignalAnalysis, self.FACTS)
        return out['rejected'][0]['error_detail'] if out['rejected'] else ''

    def test_statements_against_tool_outputs(self):
        self.assertIn('Tool 1 reports STABLE', self.detail('The trend is increasing.'))
        self.assertEqual(self.detail('B shows an increasing trend.'), '')  # about another drug
        self.assertIn('Tool 2 found 2', self.detail('The signal lacks classmate support.'))
        self.assertIn('EXACT match', self.detail('The reaction is not listed in the label.'))
        self.assertEqual(self.detail('The trend is stable.'), '')


class Explanations(unittest.TestCase):
    def detail(self, text):
        out = validate_findings(analysis(temporal=good(text + ' There were 12 reports.', ['E6', 'E1'])), ANALYST, SignalAnalysis)
        return out['rejected'][0]['error_detail'] if out['rejected'] else ''

    def test_causes_must_be_qualified(self):
        self.assertIn('States a cause as fact', self.detail('The excess is caused by co-medication.'))
        self.assertEqual(self.detail('The excess may be explained by co-medication.'), '')
        self.assertIn('Claims proof', self.detail('These data prove the association.'))
        self.assertEqual(self.detail('These data do not establish causality.'), '')
        for text in ('To confirm causality, prospective studies are needed.',
                     'Randomized trials would be required to establish causality.'):
            self.assertEqual(self.detail(text), '', text)

    def test_list_markers_are_not_numbers(self):
        self.assertEqual(self.detail('Gaps: (1) no comparator; (2) no dose data. 3) no timing.'), '')
        self.assertEqual(self.detail('The label says "discontinued due to adverse reactions".'), '')  # quotes are not claims

    def test_reporting_artifacts_must_be_qualified(self):
        detail = self.detail('The rise likely reflects reporting dynamics.')
        self.assertIn('Asserts "reporting dynamics" as fact', detail)
        self.assertIn('in: "The rise likely reflects reporting dynamics."', detail)  # the retry sees the sentence at fault
        for text in ('Causality cannot be established due to confounding factors like under-reporting.',
                     'This may be a rare event or an artifact of reporting bias in severe cohorts.',
                     'Stimulated reporting could contribute.'):
            self.assertEqual(self.detail(text), '', text)

    def test_describing_reporting_trends_is_not_an_artifact_claim(self):
        # Tool 1 measures reporting trends, so describing them is not speculation.
        for text in ('The finding describes FAERS reporting trends (persistence, case rates over years).',
                     'The finding notes limited similarity in reporting patterns among alkylators.',
                     'Due to the lack of known status in cases, no definitive conclusion on disease context can be drawn.'):
            self.assertEqual(self.detail(text), '', text)
        self.assertIn('as fact', self.detail('The recent rise reflects stimulated reporting.'))

    def test_python_may_cite_beyond_the_models_eight_items(self):
        many = [OWN['temporal'], 'E1', 'E2', 'E4', 'E7', 'E8', 'E9', 'E10']  # eight items, none stating 2.52
        out = validate_findings(analysis(temporal=good('EBGM05 was 2.52.', many)), ANALYST, SignalAnalysis)
        self.assertEqual(out['rejected'], [])
        self.assertEqual(out['accepted']['temporal']['auto_cited_ids'], ['E3'])

    def test_evidence_limitations_are_not_causal_claims(self):
        for text in ('The rate ratio is not available due to sparse data in the baseline years.',
                     'The signal is inconclusive due to the low number of case reports.',
                     'The presence of TMA complicates the interpretation of renal outcomes attributable to the drug.'):
            self.assertEqual(self.detail(text), '', text)
        for text in ('The cases arose due to co-medication.', 'The excess is driven by concomitant dexamethasone.',
                     'Renal failure is attributable to the drug.'):
            self.assertIn('States a cause as fact', self.detail(text), text)


class TrialIdentity(unittest.TestCase):
    def test_trials_of_other_products_are_not_evidence(self):
        e = entry(drug='IDECABTAGENE VICLEUCEL')
        study = lambda nct, names: {'nct_id': nct, 'title': 't', 'interventions': [{'name': n} for n in names],
                                    'results_available': True, 'adverse_events_available': True,
                                    'reaction_event_rows': {'seriousEvents': [0], 'otherEvents': []},
                                    'adverse_events': {'eventGroups': [{'id': 'G', 'title': 'Idecabtagene vicleucel arm'}],
                                                       'seriousEvents': [{'term': 'Event', 'stats': [{'groupId': 'G', 'numAffected': 2, 'numAtRisk': 50}]}]}}
        source = {'current': e, 'clinical_trial_evidence': {'status': 'RETRIEVED', 'search': {'total_count': 2},
                  'studies': [study('NCT00000001', ['Idecabtagene vicleucel']), study('NCT00000002', ['KITE-585'])]}}
        items = build_catalog(source)
        trial_rows = [i for i in items if i.get('evidential')]
        self.assertEqual([i['record'] for i in trial_rows], ['NCT00000001'])
        self.assertTrue(any('NCT00000002' in i['statement'] and 'excluded' in i['statement'] for i in items))
        self.assertIn('1 retrieved trials do not list the drug', items[[i['id'] for i in items].index('C1')]['statement'])

    def test_rows_need_an_arm_receiving_the_drug(self):
        e = entry(drug='IDECABTAGENE VICLEUCEL')
        study = {'nct_id': 'NCT00000003', 'title': 't', 'interventions': [{'name': 'Idecabtagene vicleucel'}],
                 'reaction_event_rows': {'seriousEvents': [0], 'otherEvents': []},
                 'adverse_events': {'eventGroups': [{'id': 'G1', 'title': 'Standard regimens'}],
                                    'seriousEvents': [{'term': 'Event', 'stats': [{'groupId': 'G1', 'numAffected': 2, 'numAtRisk': 50}]}]}}
        items = build_catalog({'current': e, 'clinical_trial_evidence': {'status': 'RETRIEVED', 'studies': [study]}})
        row = next(i for i in items if 'adverse event' in i['statement'])
        self.assertFalse(row.get('evidential', False))
        self.assertIn('not evidence', row['statement'])

    def test_facts(self):
        e = entry()
        e['evidence_profile']['known_safety'] = {'status': 'NOT_IDENTIFIED', 'broader_concept': {'status': 'NONE_FOUND', 'hlt_name': 'H'}}
        facts = signal_facts({'current': e})
        self.assertEqual((facts['label_status'], facts['broader_status'], facts['broader_hlt']), ('NOT_IDENTIFIED', 'NONE_FOUND', 'H'))


class Limits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = ResearchMemory(Path(self.tmp.name) / 'memory.duckdb')

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def run_with(self, model):
        return run_agent(entry(), model, self.memory, checkpoint_path=Path(self.tmp.name) / 'c.sqlite3',
                         external_client=External())

    def test_token_budget_skips_calls_beyond_the_limit(self):
        class Heavy(FakeModel):
            def generate_detailed(self, prompt, max_new_tokens=None, **kwargs):
                return {'text': self.generate(prompt), 'prompt_tokens': 58000, 'completion_tokens': 1000,  # one call uses nearly all
                        'finish_reason': 'stop', 'schema_constrained': True, 'structured_output_mode': 'json_schema'}
        result = self.run_with(Heavy())
        self.assertEqual(result['execution_metadata']['limits']['max_tokens_per_signal'], 60000)
        self.assertIn('TOKEN_BUDGET_EXCEEDED', result['execution_metadata']['limits_reached'])
        self.assertEqual(result['validation_status'], 'FAILED')  # Agent 2 could not run within budget

    def test_timeout_is_a_failed_call_that_the_retry_can_recover(self):
        class Slow(FakeModel):
            timed_out = False

            def generate(self, prompt, **kwargs):
                if '\nRole: external_evidence_researcher\n' in prompt and not self.timed_out:
                    self.timed_out = True
                    raise TimeoutError('slow')
                return super().generate(prompt, **kwargs)
        result = self.run_with(Slow())
        self.assertEqual([t['output_status'] for t in result['trace'] if t['role'] == 'external_evidence_researcher'][0], 'TIMEOUT')
        self.assertEqual(result['validation_status'], 'VALIDATED')

    def test_never_more_than_six_calls(self):
        model = FakeModel(always_invalid=True)
        result = self.run_with(model)
        self.assertLessEqual(len(model.calls), 6)
        self.assertLessEqual(result['execution_metadata']['model_calls'], 6)


if __name__ == '__main__':
    unittest.main()
