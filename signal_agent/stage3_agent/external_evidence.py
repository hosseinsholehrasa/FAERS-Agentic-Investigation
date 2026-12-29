"""Bounded, cached public evidence retrieval; credentials never enter evidence.

NCBI credentials are sent only in POST bodies to its fixed HTTPS host. SQLite
coordinates rate reservations among processes sharing the same cache file.
"""
import hashlib
import json
import os
import re
import sqlite3
import time
import threading
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .memory import timestamp
from .compact_evidence import relevant_sentences
from .terminology import DEFAULT_TERMINOLOGY, expanded_pubmed_query
from .. import config

NCBI_BASE = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
CTG_BASE = 'https://clinicaltrials.gov/api/v2/'
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / 'output/stage3/external_cache.sqlite3'


ENV_KEYS = {'NCBI_API_KEY', 'NCBI_EMAIL', 'NCBI_TOOL', 'NCBI_REQUESTS_PER_SECOND', 'OPENAI_API_KEY'}


def load_ncbi_environment(path=None):
    """Read only recognized settings from the repository .env; existing environment variables take precedence."""
    path = Path(path) if path else Path(__file__).resolve().parents[2] / '.env'
    if path.exists():
        for line in path.read_text().splitlines():
            key, separator, value = line.partition('=')
            if separator and key.strip() in ENV_KEYS:
                os.environ.setdefault(key.strip(), value.strip().strip('\"\''))


def parse_pubmed(xml):
    root = ET.fromstring(xml)
    if root.find('.//ERROR') is not None:
        raise ValueError('PubMed returned an error')

    def text(node):
        return ''.join(node.itertext()).strip() if node is not None else None

    articles = []
    for record in root.findall('./PubmedArticle'):
        citation = record.find('MedlineCitation')
        article = citation.find('Article')
        pmid = citation.findtext('PMID')
        abstracts = article.findall('Abstract/AbstractText')
        articles.append({
            'pmid': pmid, 'url': f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/',
            'doi': next((text(n) for n in record.findall('PubmedData/ArticleIdList/ArticleId') if n.get('IdType') == 'doi'), None),
            'title': text(article.find('ArticleTitle')),
            'authors': [text(n.find('CollectiveName')) or ' '.join(filter(None, [n.findtext('ForeName'), n.findtext('LastName')])) for n in article.findall('AuthorList/Author')],
            'journal': article.findtext('Journal/Title'),
            'publication_date': {n.tag: text(n) for n in article.findall('Journal/JournalIssue/PubDate/*')},
            'publication_types': [text(n) for n in article.findall('PublicationTypeList/PublicationType')],
            'abstract': '\n'.join((n.get('Label', '') + ': ' if n.get('Label') else '') + text(n) for n in abstracts) or None,
            'mesh_terms': [text(n) for n in citation.findall('MeshHeadingList/MeshHeading/DescriptorName')],
        })
    return articles


def reaction_event_rows(adverse_events, reaction_terms):
    """Indices of serious/other adverse-event rows whose term names the reaction."""
    if not isinstance(adverse_events, dict):
        return None
    rows = {}
    for kind in ('seriousEvents', 'otherEvents'):
        events = adverse_events.get(kind) or []
        rows[kind] = [i for i, e in enumerate(events)
                      if (t := (e.get('term') or '').casefold()) and any(r == t or r in t for r in reaction_terms)]
        rows[f'n_{kind}'] = len(events)
    return rows


def parse_trial(study):
    protocol = study['protocolSection']
    identity = protocol.get('identificationModule', {})
    status = protocol.get('statusModule', {})
    design = protocol.get('designModule', {})
    adverse = study.get('resultsSection', {}).get('adverseEventsModule')
    nct = identity['nctId']
    return {
        'nct_id': nct, 'url': f'https://clinicaltrials.gov/study/{nct}',
        'title': identity.get('briefTitle'), 'study_status': status.get('overallStatus'),
        'study_type': design.get('studyType'), 'phase': design.get('phases', []),
        'conditions': protocol.get('conditionsModule', {}).get('conditions', []),
        'interventions': protocol.get('armsInterventionsModule', {}).get('interventions', []),
        'enrollment': design.get('enrollmentInfo'), 'start_date': status.get('startDateStruct'),
        'completion_date': status.get('completionDateStruct'),
        'results_available': bool(study.get('hasResults', study.get('resultsSection'))),
        'adverse_events_available': adverse is not None,
        # Keep source group denominators and all event statistics together.
        'adverse_events': adverse,
        'references': protocol.get('referencesModule', {}).get('references', []),
        'last_update_posted': status.get('lastUpdatePostDateStruct'),
    }


class ExternalEvidenceClient:
    def __init__(self, cache=DEFAULT_CACHE, refresh=False, timeout=30, max_retries=3, terminology_path=DEFAULT_TERMINOLOGY):
        self.terminology_path = terminology_path
        self.metrics = {"http_requests": 0, "cache_hits": 0, "failed_requests": 0}
        load_ncbi_environment()
        self._key = os.getenv('NCBI_API_KEY', '')
        self._email = os.getenv('NCBI_EMAIL', '')
        self._tool = os.getenv('NCBI_TOOL', 'FAERSSignalAgent')
        self.ncbi_rate = min(float(os.getenv('NCBI_REQUESTS_PER_SECOND', '8' if self._key else '2.5')), 10 if self._key else 3)
        if self.ncbi_rate <= 0:
            raise ValueError('NCBI_REQUESTS_PER_SECOND must be positive')
        self.refresh, self.timeout, self.max_retries = refresh, timeout, max_retries
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # Many parallel Stage 3 processes share this cache: WAL lets readers continue while one process writes,
        # and the long busy timeout makes writers wait their turn instead of failing with "database is locked".
        self.con = sqlite3.connect(cache, timeout=600, check_same_thread=False)
        self.con.execute('PRAGMA busy_timeout=600000')  # before anything that locks
        if self.con.execute('PRAGMA journal_mode').fetchone()[0].lower() != 'wal':
            try:
                self.con.execute('PRAGMA journal_mode=WAL')  # persistent: only the first process ever switches it
            except sqlite3.OperationalError:
                pass  # another process holds the database; it works in either mode
        self.con.executescript('''
          CREATE TABLE IF NOT EXISTS responses(key TEXT PRIMARY KEY, body TEXT, retrieved_at TEXT);
          CREATE TABLE IF NOT EXISTS snapshots(key TEXT, sha256 TEXT, retrieved_at TEXT, body TEXT, PRIMARY KEY(key,retrieved_at));
          CREATE TABLE IF NOT EXISTS rate_limits(service TEXT PRIMARY KEY, next_request REAL);
        ''')

    def close(self):
        self.con.close()

    def _throttle(self, service):
        interval = 1 / self.ncbi_rate if service == 'ncbi' else 0.5
        self.con.execute('BEGIN IMMEDIATE')
        try:
            row = self.con.execute('SELECT next_request FROM rate_limits WHERE service=?', (service,)).fetchone()
            scheduled = max(time.time(), row[0] if row else 0)
            self.con.execute('INSERT OR REPLACE INTO rate_limits VALUES(?,?)', (service, scheduled + interval))
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise
        time.sleep(max(0, scheduled - time.time()))

    def _request(self, service, endpoint, params):
        with self._lock:
            return self._request_locked(service, endpoint, params)

    def _request_locked(self, service, endpoint, params):
        allowed = {'ncbi': {'esearch.fcgi', 'esummary.fcgi', 'efetch.fcgi'}, 'ctg': {'studies', 'version'}}
        if endpoint not in allowed.get(service, set()) and not (service == 'ctg' and re.fullmatch(r'studies/NCT\d{8}', endpoint)):
            raise ValueError('Unsupported external endpoint')
        # Credential-free fingerprint; retrieval is identical across API keys.
        key = hashlib.sha256(json.dumps([service, endpoint, params], sort_keys=True).encode()).hexdigest()
        row = self.con.execute('SELECT body,retrieved_at FROM responses WHERE key=?', (key,)).fetchone()
        if row and not self.refresh:
            self.metrics["cache_hits"] += 1
            return {'body': row[0], 'retrieved_at': row[1], 'sha256': hashlib.sha256(row[0].encode()).hexdigest(), 'cache_hit': True}
        outgoing = dict(params)
        if service == 'ncbi':
            outgoing.update(tool=self._tool)
            if self._email: outgoing['email'] = self._email
            if self._key: outgoing['api_key'] = self._key
            request = Request(NCBI_BASE + endpoint, data=urlencode(outgoing).encode(), headers={'User-Agent': self._tool})
        else:
            request = Request(CTG_BASE + endpoint + ('?' + urlencode(params) if params else ''), headers={'User-Agent': 'FAERSSignalAgent', 'Accept': 'application/json'})
        for attempt in range(self.max_retries + 1):
            self._throttle(service)
            self.metrics["http_requests"] += 1
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode('utf-8')
                if self._key:
                    body = body.replace(self._key, '[REDACTED]')
                if params.get('retmode') == 'xml':
                    parsed = ET.fromstring(body)
                    if parsed.find('.//ERROR') is not None: raise ValueError('Remote service error')
                else:
                    parsed = json.loads(body)
                    if isinstance(parsed, dict) and (parsed.get('error') or parsed.get('esearchresult', {}).get('ERROR')):
                        raise ValueError('Remote service error')
                retrieved = timestamp()
                with self.con:
                    self.con.execute('INSERT INTO snapshots VALUES(?,?,?,?)', (key, hashlib.sha256(body.encode()).hexdigest(), retrieved, body))
                    self.con.execute('INSERT OR REPLACE INTO responses VALUES(?,?,?)', (key, body, retrieved))
                return {'body': body, 'retrieved_at': retrieved, 'sha256': hashlib.sha256(body.encode()).hexdigest(), 'cache_hit': False}
            except HTTPError as exc:
                self.metrics["failed_requests"] += 1
                retry = exc.code == 429 or 500 <= exc.code < 600
                if not retry or attempt == self.max_retries:
                    raise RuntimeError(f'{service} request failed (HTTP {exc.code})') from None
                delay = min(30, 2 ** attempt)
                retry_after = exc.headers.get('Retry-After', '') if exc.headers else ''
                if retry_after.isdigit(): delay = min(60, max(delay, int(retry_after)))
                exc.close()
                time.sleep(delay)
            except (URLError, TimeoutError, OSError):
                self.metrics["failed_requests"] += 1
                if attempt == self.max_retries:
                    raise RuntimeError(f'{service} network request failed') from None
                time.sleep(min(30, 2 ** attempt))
            except (ValueError, ET.ParseError):
                self.metrics["failed_requests"] += 1
                raise RuntimeError(f'{service} returned an invalid response') from None

    def search_pubmed(self, drug, reaction, limit=10, cutoff=None, synonyms=()):
        """Exact phrases first; only if they find nothing, PubMed's broader term mapping."""
        if not 1 <= limit <= 100:
            raise ValueError('PubMed limit must be between one and one hundred')
        if cutoff: date.fromisoformat(cutoff)
        attempts = []
        for strategy in ('title_abstract_phrases', 'automatic_term_mapping'):
            query, terminology = expanded_pubmed_query(drug, reaction, self.terminology_path, synonyms, strategy)
            params = {'db': 'pubmed', 'term': query, 'retmode': 'json', 'retmax': limit, 'sort': 'relevance'}
            if cutoff: params.update(datetype='pdat', mindate='1800/01/01', maxdate=cutoff.replace('-', '/'))
            snapshot = self._request('ncbi', 'esearch.fcgi', params)
            found = json.loads(snapshot.pop('body'))['esearchresult']
            attempts.append({'strategy': strategy, 'query': query, 'total_count': int(found['count'])})
            if found['idlist']:
                break
        return {'query': query, 'strategy': strategy, 'attempts': attempts, 'terminology': terminology,
                'publication_cutoff': cutoff, 'total_count': int(found['count']), 'pmids': found['idlist'],
                'truncated': int(found['count']) > len(found['idlist']), 'query_translation': found.get('querytranslation'),
                'snapshot': snapshot}

    def fetch_pubmed_articles(self, pmids):
        if not pmids or len(pmids) > 100 or not all(re.fullmatch(r'\d+', str(p)) for p in pmids):
            raise ValueError('Supply between one and one hundred numeric PMIDs')
        ids = ','.join(map(str, pmids))
        summary = self._request('ncbi', 'esummary.fcgi', {'db': 'pubmed', 'id': ids, 'retmode': 'json', 'version': '2.0'})
        metadata = json.loads(summary.pop('body'))['result']
        fetched = self._request('ncbi', 'efetch.fcgi', {'db': 'pubmed', 'id': ids, 'retmode': 'xml'})
        articles = parse_pubmed(fetched.pop('body'))
        for article in articles:
            article['retrieved_at'] = fetched['retrieved_at']
            article['metadata'] = metadata.get(article['pmid'], {})
        return {'articles': articles, 'summary_snapshot': summary, 'fetch_snapshot': fetched}

    def search_clinical_trials(self, drug, limit=10, condition=None):
        """Trials of the drug in the cohort's disease; trials with posted results first."""
        if not 1 <= limit <= 100:
            raise ValueError('Trial limit must be between one and one hundred')
        base = {'query.intr': drug, 'countTotal': 'true', 'format': 'json'}
        if condition:
            base['query.cond'] = condition
        nct_ids, passes = [], []
        for name, extra in (('with_posted_results', {'aggFilters': 'results:with'}), ('any_status', {})):
            snapshot = self._request('ctg', 'studies', {**base, **extra, 'pageSize': limit})
            found = json.loads(snapshot.pop('body'))
            ids = [s['protocolSection']['identificationModule']['nctId'] for s in found.get('studies', [])]
            passes.append({'pass': name, 'total_count': found.get('totalCount'), 'returned': len(ids),
                           'truncated': bool(found.get('nextPageToken')), 'snapshot': snapshot})
            nct_ids += [i for i in ids if i not in nct_ids]
            if len(nct_ids) >= limit:
                break
        return {'query': drug, 'condition': condition, 'nct_ids': nct_ids[:limit], 'passes': passes,
                'total_count': passes[0]['total_count'], 'truncated': any(p['truncated'] for p in passes),
                'snapshot': passes[0]['snapshot']}

    def fetch_clinical_trial(self, nct_id):
        if not re.fullmatch(r'NCT\d{8}', nct_id): raise ValueError('Invalid NCT identifier')
        snapshot = self._request('ctg', 'studies/' + nct_id, {'format': 'json'})
        study = parse_trial(json.loads(snapshot.pop('body')))
        study.update(retrieved_at=snapshot['retrieved_at'], snapshot=snapshot)
        return study

    def retrieve(self, candidate, limit=5, cutoff=None, include_trials=True, synonyms=()):
        started = time.perf_counter()
        before = dict(self.metrics)
        evidence = {}
        for field in ('literature_evidence', 'clinical_trial_evidence'):
            if field == 'clinical_trial_evidence' and not include_trials: continue
            try:
                if field == 'literature_evidence':
                    search = self.search_pubmed(candidate['drug'], candidate['reaction'], limit, cutoff, synonyms=synonyms)
                    records = self.fetch_pubmed_articles(search['pmids']) if search['pmids'] else {'articles': []}
                    # Sentences must name the reaction (or a synonym); drug-only sentences are not evidence of the pair.
                    groups = (search.get('terminology') or {}).get('terms') or {}
                    terms = [t['term'] for t in groups.get('reactions') or []] + [candidate['reaction']]
                    for article in records['articles']:
                        # Exact abstract sentences naming the reaction; stored so agents can cite them.
                        article['abstract_available'] = bool(article.get('abstract'))
                        article['relevant_sentences'] = relevant_sentences(article.get('abstract'), terms)
                    evidence[field] = {'status': 'RETRIEVED' if search['pmids'] else 'NO_RESULTS', 'search': search, **records, 'source': 'NCBI PubMed', 'disclaimer_url': 'https://www.ncbi.nlm.nih.gov/About/disclaimer.html'}
                else:
                    search = self.search_clinical_trials(candidate['drug'], limit,
                                                         condition=config.CTG_CONDITION_TERMS.get(candidate.get('cohort')))
                    studies = [self.fetch_clinical_trial(nct) for nct in search['nct_ids']]
                    # Adverse-event rows naming the reaction (or a synonym), stored so agents cite them.
                    reaction_terms = sorted({t.casefold() for t in [candidate['reaction'], *(s['term'] for s in synonyms)]})
                    search['reaction_terms'] = reaction_terms
                    for study in studies:
                        study['reaction_event_rows'] = reaction_event_rows(study.get('adverse_events'), reaction_terms)
                    evidence[field] = {'status': 'RETRIEVED' if studies else 'NO_RESULTS', 'search': search, 'studies': studies, 'source': 'ClinicalTrials.gov', 'modifications': 'Selected protocol fields; adverse event module preserved verbatim', 'historical_cutoff_applied': False}
            except (RuntimeError, ValueError, KeyError, TypeError, ET.ParseError):
                # No raw exception strings: URLs/bodies can contain credentials.
                evidence[field] = {'status': 'RETRIEVAL_FAILED', 'error': 'External retrieval failed; inspect configuration or retry', 'attempted_at': timestamp()}
        delta = {k: self.metrics[k] - before[k] for k in before}
        for value in list(evidence.values())[:1]:
            value["retrieval_metrics"] = {**delta, "elapsed_seconds": time.perf_counter() - started}
        return evidence
