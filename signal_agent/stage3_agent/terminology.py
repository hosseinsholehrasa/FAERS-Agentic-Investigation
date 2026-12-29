"""Reproducible terminology expansion; no LLM-generated synonyms."""
import hashlib
import json
import re
from pathlib import Path

DEFAULT_TERMINOLOGY = Path(__file__).with_name('pubmed_terminology.json')


MAX_REACTION_SYNONYMS = 15
SYNONYM_RANK = {'EXACT': 0, 'MEDDRA_LLT': 1, 'RELATED': 2}


def _valid(term):
    return isinstance(term, str) and term.strip() and len(term) <= 200 and not any(c in term for c in '\r\n"[]')


def reaction_synonyms(entry):
    """Literal MedDRA PT/LLT and curated related terms already used by Tool 6."""
    terms = ((entry.get('evidence_profile') or {}).get('known_safety') or {}).get('search_terms') or []
    literal = [t for t in terms if t.get('variant') == 'LITERAL' and t.get('match_type') in SYNONYM_RANK and _valid(t.get('term'))]
    literal.sort(key=lambda t: SYNONYM_RANK[t['match_type']])  # stable: Tool 6 order within a type
    return [{'term': t['term'], 'relationship': t['match_type'].lower(), 'source': f"stage2.known_safety.search_terms:{t.get('source')}"}
            for t in literal[:MAX_REACTION_SYNONYMS]]


def expanded_pubmed_query(drug, reaction, terminology_path=DEFAULT_TERMINOLOGY, synonyms=(), strategy='title_abstract_phrases'):
    """Controlled PubMed query.

    title_abstract_phrases: every drug and reaction term as a quoted [Title/Abstract] phrase.
    automatic_term_mapping: broader fallback; reaction terms unquoted and untagged so PubMed
    maps them to MeSH and searches their words (drug terms stay quoted phrases).
    """
    raw = Path(terminology_path).read_bytes()
    vocabulary = json.loads(raw)
    groups = {}
    for kind, original in [('drugs', drug), ('reactions', reaction)]:
        terms = [{'term': original.strip(), 'relationship': 'original_term', 'source': 'candidate_signal'}]
        for alias in vocabulary.get(kind, {}).get(original.upper().strip(), []):
            terms.append({**alias, 'source': 'curated_terminology'})
        if kind == 'reactions':
            terms.extend(t for t in synonyms if _valid(t.get('term')))
        if kind == 'drugs':
            from .. import config
            # Only whole-string LIKE patterns; internal wildcards are not aliases.
            for cohort in config.COHORTS.values():
                for item in cohort.all_drugs():
                    if item.canonical.upper() == original.upper().strip():
                        for pattern in item.name_patterns:
                            match = re.fullmatch(r'%?([A-Z0-9][A-Z0-9 -]*?)%?', pattern)
                            if match:
                                terms.append({'term': match[1], 'relationship': 'configured_drug_name',
                                              'source': f'config.COHORTS.{cohort.name}.drugs.name_patterns'})
        unique = []
        seen = set()
        for term in terms:
            value = term['term']
            if not isinstance(value, str) or not value.strip() or len(value) > 200 or any(c in value for c in '\r\n"[]'):
                raise ValueError('Invalid controlled search term')
            if value.casefold() not in seen:
                seen.add(value.casefold())
                unique.append(term)
        if len(unique) > 30:
            raise ValueError('Too many controlled search terms')
        groups[kind] = unique
    drug_clause = '(' + ' OR '.join(f'"{t["term"]}"[Title/Abstract]' for t in groups['drugs']) + ')'
    if strategy == 'title_abstract_phrases':
        reaction_clause = '(' + ' OR '.join(f'"{t["term"]}"[Title/Abstract]' for t in groups['reactions']) + ')'
    elif strategy == 'automatic_term_mapping':
        words = [re.sub(r'[^\w\s-]', ' ', t['term']).strip() for t in groups['reactions']]
        reaction_clause = '(' + ' OR '.join(f'({w})' for w in dict.fromkeys(words) if w) + ')'
    else:
        raise ValueError('Unknown PubMed search strategy')
    clauses = [drug_clause, reaction_clause]
    return ' AND '.join(clauses), {'version': vocabulary['version'], 'strategy': strategy, 'sha256': hashlib.sha256(raw).hexdigest(),
                                  'provenance': vocabulary['provenance'], 'terms': groups,
                                  'expanded_terms_sha256': hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()}
