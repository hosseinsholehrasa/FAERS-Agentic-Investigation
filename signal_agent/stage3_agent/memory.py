"""DuckDB research memory; SQLite is reserved for workflow checkpoints/API cache."""
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class ResearchMemory:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(Path(path).resolve())
        self.con = duckdb.connect(str(path))
        self.lock = threading.RLock()
        self.con.execute('''CREATE SEQUENCE IF NOT EXISTS investigation_ids''')
        self.con.execute('''CREATE SEQUENCE IF NOT EXISTS review_ids''')
        self.con.execute('''CREATE TABLE IF NOT EXISTS investigations (
          id BIGINT PRIMARY KEY DEFAULT nextval('investigation_ids'), run_id VARCHAR UNIQUE,
          signal_id VARCHAR, version VARCHAR, cohort VARCHAR, drug VARCHAR, reaction VARCHAR,
          drug_class VARCHAR, evidence VARCHAR, result VARCHAR, created_at VARCHAR)''')
        self.con.execute('''CREATE TABLE IF NOT EXISTS reviews (
          id BIGINT PRIMARY KEY DEFAULT nextval('review_ids'), token VARCHAR UNIQUE,
          investigation_id BIGINT, reviewer VARCHAR, approved BOOLEAN,
          correction VARCHAR, created_at VARCHAR)''')

    def close(self):
        self.con.close()

    def save(self, entry, version, result, run_id=None, created_at=None):
        c = entry['candidate_signal']
        run_id = run_id or str(uuid.uuid4())
        with self.lock:
            existing = self.con.execute('SELECT id FROM investigations WHERE run_id=?', [run_id]).fetchone()
            if existing:
                return existing[0]
            row = self.con.execute('''INSERT INTO investigations
                (run_id,signal_id,version,cohort,drug,reaction,drug_class,evidence,result,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?) RETURNING id''',
                [run_id, entry['signal_id'], version, c['cohort'], c['drug'], c['reaction'],
                 c['drug_class'], json.dumps(entry), json.dumps(result), created_at or timestamp()]).fetchone()
            return row[0]

    def review(self, investigation_id, reviewer, approved, correction, token=None, created_at=None):
        if (type(approved) is not bool or not isinstance(reviewer, str) or not reviewer.strip()
                or not isinstance(correction, str) or not correction.strip()):
            raise ValueError('Reviewer, boolean decision and review text are required')
        with self.lock:
            row = self.con.execute('SELECT result FROM investigations WHERE id=?', [investigation_id]).fetchone()
            if row is None:
                raise ValueError('Unknown investigation')
            if approved and json.loads(row[0])['status'] != 'AWAITING_REVIEW':
                raise ValueError('Cannot approve an investigation that failed validation')
            self.con.execute('''INSERT INTO reviews(token,investigation_id,reviewer,approved,correction,created_at)
                VALUES(?,?,?,?,?,?) ON CONFLICT(token) DO NOTHING''',
                [token or str(uuid.uuid4()), investigation_id, reviewer, approved, correction, created_at or timestamp()])

    def retrieve(self, candidate, limit=8):
        with self.lock:
            rows = self.con.execute('''
              SELECT i.id,i.signal_id,i.version,i.drug,i.reaction,r.reviewer,r.correction,r.created_at,i.result
              FROM investigations i JOIN reviews r ON r.investigation_id=i.id
              WHERE r.id=(SELECT MAX(id) FROM reviews WHERE investigation_id=i.id)
                AND r.approved AND i.cohort=? AND (i.drug=? OR i.reaction=? OR i.drug_class=?)
              ORDER BY r.id DESC LIMIT ?''',
              [candidate['cohort'], candidate['drug'], candidate['reaction'], candidate['drug_class'], limit]).fetchall()
        history = []
        for row in rows:
            item = dict(zip(['id','signal_id','version','drug','reaction','reviewer','correction','created_at','result'], row))
            saved = json.loads(item.pop('result'))
            # The whole approved result: six tool findings, their external evaluations, Python's counts and the summary.
            item['approved_analysis'] = ({**saved['agent_results'], 'evaluation_summary': saved.get('evaluation_summary')}
                                         if saved.get('agent_results') else saved.get('analysis'))
            item['source_version'] = saved.get('source_version')
            excerpts = []
            def collect(value):
                if isinstance(value, dict):
                    if isinstance(value.get('evidence'), list):
                        # Evidence-ID findings carry the statements Python verified when they were accepted.
                        for ev in value['evidence']:
                            excerpt = {'id': ev.get('id'), 'statement': ev.get('statement'), 'kind': ev.get('kind')}
                            if excerpt not in excerpts:
                                excerpts.append(excerpt)
                    if {'path', 'value'} <= set(value) <= {'path', 'value', 'auto_cited'} and saved.get('source'):
                        from .schemas import resolve
                        try:
                            original = resolve(saved['source'], value['path'])
                            if type(original) is type(value['value']) and original == value['value']:
                                excerpt = {'path': value['path'], 'value': original}
                                if excerpt not in excerpts:
                                    excerpts.append(excerpt)
                        except (ValueError, KeyError, TypeError, IndexError):
                            pass
                    else:
                        for child in value.values():
                            collect(child)
                elif isinstance(value, list):
                    for child in value:
                        collect(child)
            collect(item['approved_analysis'])
            item['approved_source_excerpts'] = excerpts
            history.append(item)
        return history
