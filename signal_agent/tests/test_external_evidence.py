import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs

from signal_agent.stage3_agent.external_evidence import ExternalEvidenceClient, parse_pubmed, parse_trial

XML = '''<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
<ArticleTitle>A <i>case</i> report</ArticleTitle><Journal><Title>Journal</Title><JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue></Journal>
<Abstract><AbstractText Label="RESULTS">Reported event.</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Case Reports</PublicationType></PublicationTypeList>
</Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.test/article</ArticleId></ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>'''


class ExternalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {'NCBI_API_KEY': 'fake-test-secret', 'NCBI_EMAIL': 'test@example.org', 'NCBI_REQUESTS_PER_SECOND': '8'})
        self.env.start()
        self.client = ExternalEvidenceClient(Path(self.tmp.name) / 'cache.db', max_retries=1)
        self.rate = patch.object(self.client, '_throttle')
        self.rate.start()

    def tearDown(self):
        self.client.close()
        self.rate.stop()
        self.env.stop()
        self.tmp.cleanup()

    def test_secret_post_body_and_cache(self):
        with patch('signal_agent.stage3_agent.external_evidence.urlopen', return_value=io.BytesIO(b'{"esearchresult":{"count":"1","idlist":["123"]}}')) as request:
            found = self.client.search_pubmed('DRUG', 'EVENT', cutoff='2025-12-31')
            sent = request.call_args.args[0]
            self.assertNotIn('fake-test-secret', sent.full_url)
            params = parse_qs(sent.data.decode())
            self.assertEqual(params['api_key'], ['fake-test-secret'])
            self.assertEqual(params['maxdate'], ['2025/12/31'])
            self.assertEqual(found['pmids'], ['123'])
            cached = self.client.search_pubmed('DRUG', 'EVENT', cutoff='2025-12-31')
            self.assertTrue(cached['snapshot']['cache_hit'])
            self.assertEqual(request.call_count, 1)
            for row in self.client.con.execute('SELECT key,body FROM responses'):
                self.assertNotIn('fake-test-secret', repr(row))

    def test_xml_parsing_and_missing_abstract(self):
        articles = parse_pubmed(XML)
        self.assertEqual(articles[0]['title'], 'A case report')
        self.assertEqual(articles[0]['abstract'], 'RESULTS: Reported event.')
        self.assertEqual(articles[0]['doi'], '10.test/article')
        no_abstract = XML.replace('<Abstract><AbstractText Label="RESULTS">Reported event.</AbstractText></Abstract>', '')
        self.assertIsNone(parse_pubmed(no_abstract)[0]['abstract'])

    def test_summary_and_xml_fetch(self):
        with patch('signal_agent.stage3_agent.external_evidence.urlopen', side_effect=[
            io.BytesIO(b'{"result":{"123":{"title":"A case report"}}}'), io.BytesIO(XML.encode())]):
            fetched = self.client.fetch_pubmed_articles(['123'])
        self.assertEqual(fetched['articles'][0]['pmid'], '123')
        self.assertTrue(fetched['articles'][0]['retrieved_at'])

    def test_synonyms_from_tool6_and_reaction_rows(self):
        from signal_agent.stage3_agent.external_evidence import reaction_event_rows
        from signal_agent.stage3_agent.terminology import expanded_pubmed_query, reaction_synonyms
        e = {'evidence_profile': {'known_safety': {'search_terms': [
            {'term': 'HLH', 'match_type': 'RELATED', 'source': 'curated_mapping', 'variant': 'LITERAL'},
            {'term': 'EVENTS', 'match_type': 'EXACT', 'source': 'meddra_pt', 'variant': 'INFLECTION'},
            {'term': 'EVENT TERM', 'match_type': 'MEDDRA_LLT', 'source': 'meddra_llt', 'variant': 'LITERAL'}]}}}
        synonyms = reaction_synonyms(e)
        self.assertEqual([t['term'] for t in synonyms], ['EVENT TERM', 'HLH'])  # literal only, LLT before related
        query, _ = expanded_pubmed_query('DRUG', 'EVENT', synonyms=synonyms)
        self.assertIn('"HLH"[Title/Abstract]', query)
        broad, _ = expanded_pubmed_query('DRUG', 'EVENT', synonyms=synonyms, strategy='automatic_term_mapping')
        self.assertIn('(EVENT TERM)', broad)
        ae = {'seriousEvents': [{'term': 'Anaemia'}, {'term': 'Haemolytic anaemia'}], 'otherEvents': []}
        self.assertEqual(reaction_event_rows(ae, ['haemolytic anaemia'])['seriousEvents'], [1])

    def test_trials_without_posted_results(self):
        study = {'protocolSection': {'identificationModule': {'nctId': 'NCT00000001'}}}
        result = parse_trial(study)
        self.assertFalse(result['results_available'])
        self.assertFalse(result['adverse_events_available'])
        self.assertIsNone(result['adverse_events'])
        study['resultsSection'] = {'adverseEventsModule': {'eventGroups': [{'id': 'EG1', 'seriousNumAtRisk': 50}]}}
        self.assertEqual(parse_trial(study)['adverse_events'], study['resultsSection']['adverseEventsModule'])

    def test_no_hits_distinct_from_failure(self):
        with patch.object(self.client, 'search_pubmed', return_value={'pmids': []}):
            self.assertEqual(self.client.retrieve({'drug': 'D', 'reaction': 'R'}, include_trials=False)['literature_evidence']['status'], 'NO_RESULTS')
        with patch.object(self.client, 'search_pubmed', side_effect=RuntimeError('fake-test-secret')):
            evidence = self.client.retrieve({'drug': 'D', 'reaction': 'R'}, include_trials=False)
            self.assertEqual(evidence['literature_evidence']['status'], 'RETRIEVAL_FAILED')
            self.assertNotIn('fake-test-secret', json.dumps(evidence))

    def test_retry_and_redacted_network_errors(self):
        with patch('signal_agent.stage3_agent.external_evidence.time.sleep'), patch('signal_agent.stage3_agent.external_evidence.urlopen', side_effect=[
            HTTPError('secret-url', 429, 'error', {}, io.BytesIO()), io.BytesIO(b'{"esearchresult":{"count":"0","idlist":[]}}'), io.BytesIO(b'{"esearchresult":{"count":"0","idlist":[]}}')]) as request:
            found = self.client.search_pubmed('D', 'R')
            # one retried exact-phrase search, then the broader fallback because nothing was found
            self.assertEqual(request.call_count, 3)
            self.assertEqual([a['strategy'] for a in found['attempts']], ['title_abstract_phrases', 'automatic_term_mapping'])
        with patch('signal_agent.stage3_agent.external_evidence.time.sleep'), patch('signal_agent.stage3_agent.external_evidence.urlopen', side_effect=URLError('fake-test-secret')):
            with self.assertRaisesRegex(RuntimeError, '^ncbi network request failed$'):
                self.client.search_pubmed('OTHER', 'R')

    def test_client_requests_work_in_graph_worker_thread(self):
        from concurrent.futures import ThreadPoolExecutor
        with patch('signal_agent.stage3_agent.external_evidence.urlopen', side_effect=lambda *a, **k: io.BytesIO(b'{"esearchresult":{"count":"0","idlist":[]}}')):
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(self.client.search_pubmed, 'D', 'R').result()
        self.assertEqual(result['total_count'], 0)

    def test_no_key_rate_limit(self):
        with patch.dict(os.environ, {'NCBI_API_KEY': '', 'NCBI_REQUESTS_PER_SECOND': '8'}):
            client = ExternalEvidenceClient(Path(self.tmp.name) / 'nokey.db')
            self.assertLessEqual(client.ncbi_rate, 3)
            client.close()

    def test_refresh_preserves_snapshots(self):
        with patch('signal_agent.stage3_agent.external_evidence.urlopen', side_effect=[
            io.BytesIO(b'{"esearchresult":{"count":"0","idlist":[]}}'), io.BytesIO(b'{"esearchresult":{"count":"0","idlist":[]}}'),
            io.BytesIO(b'{"esearchresult":{"count":"1","idlist":["123"]}}')]):
            self.client.search_pubmed('D', 'R')  # exact phrases and fallback both empty
            self.client.refresh = True
            refreshed = self.client.search_pubmed('D', 'R')  # exact phrases now find one; no fallback
        self.assertEqual(refreshed['strategy'], 'title_abstract_phrases')
        self.assertEqual(self.client.con.execute('SELECT COUNT(*) FROM snapshots').fetchone()[0], 3)


if __name__ == '__main__':
    unittest.main()
