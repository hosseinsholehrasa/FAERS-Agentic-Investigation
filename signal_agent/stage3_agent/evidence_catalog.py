"""Numbered evidence statements for the agents; Python keeps the mapping to the source.

The model never writes JSON paths. It reads short statements such as
"E3: EBGM05 = 2.52" and cites their IDs. Each item keeps the source paths and raw
values behind its statement, so every cited claim stays traceable and checkable.

IDs are stable for a given source: one counter per prefix, items in a fixed order.
  E  FAERS statistics and the six Stage 2 tools (incl. Python-computed comparisons)
  X  related signals in the same cohort
  M  approved earlier investigations (memory)
  P  PubMed searches, articles and abstract sentences
  C  ClinicalTrials.gov searches, trials and adverse-event rows
"""
import re

from .compact_evidence import build_compact_evidence, build_derived

KINDS = {'E': 'faers_and_tools', 'P': 'pubmed', 'C': 'clinical_trial'}
# Agent 1 interprets the six tools (E). Agent 2 assesses Agent 1's claims against PubMed and trials (P, C); it also
# sees the E items so the FAERS numbers it restates are checkable, but only P and C items can support a claim.
ROLE_PREFIXES = {'signal_analyst': ('E',), 'external_evidence_researcher': ('E', 'P', 'C')}


def fmt(value):
    if value is None:
        return 'not available'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.1f}' if abs(value) >= 100 else f'{value:.2f}' if abs(value) >= 1 else f'{value:.4f}'
    return str(value)


def _get(data, *keys):
    for key in keys:
        if isinstance(data, list) and isinstance(key, int):
            data = data[key] if key < len(data) else None
        else:
            data = data.get(key) if isinstance(data, dict) else None
    return data


def _direction(difference):
    if type(difference) not in (int, float):
        return ''
    return ', cases higher' if difference > 0 else ', cases lower' if difference < 0 else ', no difference'


class Catalog:
    def __init__(self):
        self.items, self.counters = [], {}

    def add(self, prefix, statement, values=(), record=None, evidential=False, topic=None, can_support=False):
        """values: (path, value) pairs behind the statement; only numbers are checked."""
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        item = {'id': f'{prefix}{self.counters[prefix]}', 'kind': KINDS[prefix], 'statement': statement,
                'paths': [p for p, _ in values], 'values': [v for _, v in values]}
        if topic:
            item['topic'] = topic
        if record:
            item['record'] = record
        if evidential:
            item['evidential'] = True  # addresses the drug-reaction pair (a relevant sentence or a drug-arm result row)
        if can_support:
            item['can_support'] = True  # may be cited for SUPPORTED
        self.items.append(item)
        return item


def _faers_and_tools(cat, entry, derived):
    p = entry.get('evidence_profile') or {}
    compact = build_compact_evidence(entry)['evidence_profile']
    base = '/current/evidence_profile'
    st = p.get('statistical_signal') or {}
    sp = f'{base}/statistical_signal'
    if 'a' in st:
        cat.add('E', f'Case count (reports with drug and reaction) = {fmt(st["a"])}', [(f'{sp}/a', st['a'])])
    if 'ror' in st:
        cat.add('E', f'ROR = {fmt(st["ror"])} (95% CI {fmt(st.get("ror_lower_ci"))} to {fmt(st.get("ror_upper_ci"))})',
                [(f'{sp}/{k}', st.get(k)) for k in ('ror', 'ror_lower_ci', 'ror_upper_ci') if k in st])
    for key, label in (('prr', 'PRR'), ('ebgm05', 'EBGM05')):
        if key in st:
            cat.add('E', f'{label} = {fmt(st[key])}', [(f'{sp}/{key}', st[key])])

    t, tp = p.get('temporal_evidence') or {}, f'{base}/temporal_evidence'
    if t:
        cat.add('E', f'Temporal persistence: event reported in {fmt(t.get("years_with_event"))} of '
                f'{fmt(t.get("years_with_drug"))} eligible years (persistence fraction {fmt(t.get("persistence_fraction"))})',
                [(f'{tp}/{k}', t.get(k)) for k in ('years_with_event', 'years_with_drug', 'persistence_fraction')])
        td = t.get('trend_details') or {}
        cat.add('E', f'Temporal trend: {fmt(t.get("trend"))}' + (
            f'; case rate {fmt(td.get("early_case_rate"))} in {"-".join(map(str, td.get("early_period") or []))} vs '
            f'{fmt(td.get("late_case_rate"))} in {"-".join(map(str, td.get("late_period") or []))} '
            f'(rate ratio {fmt(td.get("rate_ratio"))}){"; low count warning" if td.get("low_count_warning") else ""}' if td else ''),
            [(f'{tp}/trend', t.get('trend'))] + [(f'{tp}/trend_details/{k}', td.get(k))
                                                 for k in ('early_case_rate', 'late_case_rate', 'rate_ratio') if k in td])
        earlier = _get(derived, 'temporal_evidence', 'earlier_years_summary')
        if earlier:
            cat.add('E', f'Years {earlier["first_year"]}-{earlier["last_year"]} combined: {fmt(earlier["case_reports"])} case reports '
                    f'of {fmt(earlier["drug_reports"])} drug reports (rate {fmt(earlier["case_rate"])})',
                    [(f'/derived/temporal_evidence/earlier_years_summary/{k}', earlier[k])
                     for k in ('case_reports', 'drug_reports', 'case_rate')])
        for index in (_get(compact, 'temporal_evidence', 'by_year') or {}):
            y = t['by_year'][int(index)]
            cat.add('E', f'Year {y["year"]}: {fmt(y["case_reports"])} case reports of {fmt(y["drug_reports"])} drug reports '
                    f'(rate {fmt(y["case_rate"])})',
                    [(f'{tp}/by_year/{index}/{k}', y[k]) for k in ('case_reports', 'drug_reports', 'case_rate')])
        if t.get('data_status'):
            cat.add('E', f'Temporal data status: {", ".join(t["data_status"])}', [(f'{tp}/data_status', t['data_status'])])

    c, cp = p.get('class_evidence') or {}, f'{base}/class_evidence'
    if c:
        cat.add('E', f'Drug class {fmt(c.get("drug_class"))}: {fmt(c.get("n_supporting"))} of {fmt(c.get("n_evaluable"))} evaluable '
                f'classmates support the signal (support fraction {fmt(c.get("support_fraction"))}; '
                f'{fmt(c.get("n_classmates"))} classmates, coverage {fmt(c.get("classmate_coverage"))})',
                [(f'{cp}/{k}', c.get(k)) for k in ('n_supporting', 'n_evaluable', 'support_fraction', 'n_classmates', 'classmate_coverage')])
        for index in (_get(compact, 'class_evidence', 'classmates') or {}):
            m = c['classmates'][int(index)]
            cat.add('E', f'Classmate {m.get("drug")}: {fmt(m.get("case_count"))} cases, ROR lower CI {fmt(m.get("ror_lower_ci"))}, '
                    f'{m.get("evidence_status")}', [(f'{cp}/classmates/{index}/{k}', m.get(k)) for k in ('case_count', 'ror_lower_ci')])
        if c.get('data_status'):
            cat.add('E', f'Class data status: {", ".join(c["data_status"])}', [(f'{cp}/data_status', c['data_status'])])

    d, dp = p.get('disease_context') or {}, f'{base}/disease_context'
    if d:
        diff = d.get('advanced_status_documentation_difference')
        cat.add('E', f'Advanced-disease status documented in {fmt(d.get("case_advanced_documentation_rate"))} of cases vs '
                f'{fmt(d.get("noncase_advanced_documentation_rate"))} of non-cases (difference {fmt(diff)}{_direction(diff)}); '
                'this measures documentation, not disease severity',
                [(f'{dp}/{k}', d.get(k)) for k in ('case_advanced_documentation_rate', 'noncase_advanced_documentation_rate',
                                                   'advanced_status_documentation_difference')])
        cat.add('E', f'Disease status known for {fmt(d.get("case_status_coverage"))} of cases and '
                f'{fmt(d.get("noncase_status_coverage"))} of non-cases' + ('; low count warning' if d.get('low_count_warning') else ''),
                [(f'{dp}/{k}', d.get(k)) for k in ('case_status_coverage', 'noncase_status_coverage')])
        if d.get('data_status'):
            cat.add('E', f'Disease-context data status: {", ".join(d["data_status"])}', [(f'{dp}/data_status', d['data_status'])])

    m, mp = p.get('comedication_dependency') or {}, f'{base}/comedication_dependency'
    if m:
        diff = m.get('any_comedication_prevalence_difference')
        cat.add('E', f'Any co-medication recorded in {fmt(m.get("any_comedication_case_prevalence"))} of cases vs '
                f'{fmt(m.get("any_comedication_noncase_prevalence"))} of non-cases (difference {fmt(diff)}{_direction(diff)})',
                [(f'{mp}/{k}', m.get(k)) for k in ('any_comedication_case_prevalence', 'any_comedication_noncase_prevalence',
                                                   'any_comedication_prevalence_difference')])
        for index in (_get(compact, 'comedication_dependency', 'co_drugs') or {}):
            x = m['co_drugs'][int(index)]
            diff = x.get('prevalence_difference')
            cat.add('E', f'Co-drug {x.get("co_drug")}: {fmt(x.get("case_count"))} cases ({fmt(x.get("case_prevalence"))}) vs '
                    f'{fmt(x.get("noncase_count"))} non-cases ({fmt(x.get("noncase_prevalence"))}), difference {fmt(diff)}'
                    f'{_direction(diff)}' + ('; low count' if x.get('low_count_warning') else ''),
                    [(f'{mp}/co_drugs/{index}/{k}', x.get(k)) for k in ('case_count', 'noncase_count', 'case_prevalence',
                                                                        'noncase_prevalence', 'prevalence_difference')])
        if m.get('data_status'):
            cat.add('E', f'Co-medication data status: {", ".join(m["data_status"])}', [(f'{mp}/data_status', m['data_status'])])

    s, sp2 = p.get('patient_severity') or {}, f'{base}/patient_severity'
    if s:
        for label, key, diff_key in (('Serious outcome', 'serious_proportion', 'serious_prevalence_difference'),
                                     ('Death', 'death_proportion', 'death_prevalence_difference'),
                                     ('Hospitalisation', 'hospitalization_proportion', 'hospitalization_prevalence_difference')):
            case, noncase = _get(s, 'seriousness', key), _get(s, 'noncase_seriousness', key)
            diff = _get(s, 'severity_differences', diff_key)
            if case is None and diff is None:
                continue
            cat.add('E', f'{label}: {fmt(case)} of cases vs {fmt(noncase)} of non-cases (difference {fmt(diff)}{_direction(diff)})',
                    [(f'{sp2}/seriousness/{key}', case), (f'{sp2}/noncase_seriousness/{key}', noncase),
                     (f'{sp2}/severity_differences/{diff_key}', diff)])
        demo = s.get('demographics') or {}
        if demo:
            cat.add('E', f'Age known for {fmt(demo.get("age_coverage"))} and sex for {fmt(demo.get("sex_coverage"))} of cases',
                    [(f'{sp2}/demographics/{k}', demo.get(k)) for k in ('age_coverage', 'sex_coverage')])
        if s.get('data_status'):
            cat.add('E', f'Severity data status: {", ".join(s["data_status"])}', [(f'{sp2}/data_status', s['data_status'])])

    k, kp = p.get('known_safety') or {}, f'{base}/known_safety'
    if k:
        cat.add('E', f'FDA label match for the reaction term: {fmt(k.get("status"))} (ignoring flagged matches: '
                f'{fmt(k.get("status_unflagged"))}); {fmt(k.get("matched_label_sets"))} of {fmt(k.get("label_sets_checked"))} '
                'label sets matched; NOT_IDENTIFIED means no terminology match, not proof the label is silent',
                [(f'{kp}/{x}', k.get(x)) for x in ('status', 'status_unflagged', 'matched_label_sets', 'label_sets_checked')],
                topic='label_status')
        b = k.get('broader_concept')
        if isinstance(b, dict):
            cat.add('E', f'Broader label concept (MedDRA HLT "{b.get("hlt_name")}", {fmt(b.get("terms_checked"))} sibling terms): '
                    f'{b.get("status")}' + (f' in {fmt(b.get("matched_label_sets"))} label sets' if b.get('status') == 'BROADER_CONCEPT_FOUND' else '')
                    + ('; a large HLT is a generic concept' if (b.get('terms_checked') or 0) > 300 else ''),
                    [(f'{kp}/broader_concept/status', b.get('status')), (f'{kp}/broader_concept/terms_checked', b.get('terms_checked'))],
                    topic='broader_concept')
            for j, m in enumerate((b.get('matches') or [])[:3]):
                flags = f'; flags: {", ".join(m["context_flags"])}' if m.get('context_flags') else ''
                cat.add('E', f'Broader label match in {m.get("section")}: "{m.get("matched_text")}" (under the same HLT): '
                        f'"{m.get("snippet")}"{flags}', [(f'{kp}/broader_concept/matches/{j}/snippet', m.get('snippet'))],
                        evidential=True, topic='broader_concept')
        for section, kept in (_get(compact, 'known_safety', 'sections') or {}).items():
            for index in kept['matches']:
                match = k['sections'][section]['matches'][int(index)]
                flags = f'; flags: {", ".join(match["context_flags"])}' if match.get('context_flags') else ''
                cat.add('E', f'Label section {section} ({match.get("match_type")}): "{match.get("snippet")}"{flags}',
                        [(f'{kp}/sections/{section}/matches/{index}/snippet', match.get('snippet'))], evidential=True)


def _names(text, terms):
    folded = str(text or '').casefold()
    return any(t.casefold() in folded for t in terms if t and len(t.strip()) >= 3)


def reaction_terms(source):
    """The reaction and its retrieval synonyms (Tool 6 terminology), as used for PubMed and trial matching."""
    lit = source.get('literature_evidence') or {}
    terms = [t.get('term') for t in (((lit.get('search') or {}).get('terminology') or {}).get('terms') or {}).get('reactions') or []]
    terms += ((source.get('clinical_trial_evidence') or {}).get('search') or {}).get('reaction_terms') or []
    terms.append(((source.get('current') or {}).get('candidate_signal') or {}).get('reaction'))
    return sorted({t for t in terms if isinstance(t, str) and t.strip()}, key=str.casefold)


def _pubmed(cat, lit, drugs, reactions):
    if not isinstance(lit, dict):
        return
    search = lit.get('search') or {}
    cat.add('P', f'PubMed search: {lit.get("status")}' + (
        f', {fmt(search.get("total_count"))} results ({search.get("strategy")})' if search else ''),
        [('/literature_evidence/search/total_count', search.get('total_count'))] if search else [])
    for i, a in enumerate(lit.get('articles') or []):
        date = a.get('publication_date') or {}
        record = f'PMID {a.get("pmid")}'
        names_drug_ = names_drug(f'{a.get("title") or ""} {a.get("abstract") or ""}', drugs)
        cat.add('P', f'{record}: "{a.get("title")}" ({a.get("journal")}, {date.get("Year") or date.get("MedlineDate") or "n.d."}; '
                f'{", ".join(a.get("publication_types") or [])})' + ('' if names_drug_ else '; the article does not name the drug'),
                [(f'/literature_evidence/articles/{i}/pmid', a.get('pmid'))], record=record)
        for j, sentence in enumerate(a.get('relevant_sentences') or []):
            # Evidence only when the sentence names the reaction and the article is about the drug.
            relevant = names_drug_ and _names(sentence, reactions)
            cat.add('P', f'{record} abstract: "{sentence}"' + ('' if relevant else (
                        '; not evidence: the sentence does not name the reaction' if names_drug_ else
                        '; not evidence: the article does not name the drug')),
                    [(f'/literature_evidence/articles/{i}/relevant_sentences/{j}', sentence)], record=record,
                    evidential=relevant, can_support=relevant)
        if not a.get('abstract'):
            cat.add('P', f'{record}: no abstract available', [], record=record)


def _normal(text):
    return ' ' + re.sub(r'[^A-Z0-9]+', ' ', str(text).upper()).strip() + ' '


def drug_terms(source):
    """The drug's names used for retrieval: the candidate name, curated aliases and configured names."""
    lit = source.get('literature_evidence') or {}
    terms = [t.get('term') for t in (((lit.get('search') or {}).get('terminology') or {}).get('terms') or {}).get('drugs') or []]
    drug = ((source.get('current') or {}).get('candidate_signal') or {}).get('drug')
    if not terms and drug:
        try:
            from .terminology import expanded_pubmed_query
            terms = [t['term'] for t in expanded_pubmed_query(drug, drug)[1]['terms']['drugs']]
        except Exception:  # terminology unavailable: the candidate name still identifies the drug
            terms = [drug]
    return [t for t in dict.fromkeys(terms + [drug]) if t]


def names_drug(text, terms):
    hay = _normal(text)
    return any(_normal(t) in hay for t in terms if len(_normal(t).strip()) >= 3)


def trial_uses_drug(study, terms):
    """True when one of the trial's listed interventions (name or other names) is the drug."""
    for iv in study.get('interventions') or []:
        if names_drug(' '.join([iv.get('name') or ''] + list(iv.get('otherNames') or [])), terms):
            return True
    return False


def arm_comparison(stats, drug_arms):
    """Python's comparison of the reaction's rate in arms receiving the drug against the other arms (no statistical test).

    Returns (category, statement note). HIGHER_IN_DRUG_ARMS supports an association; the other categories describe
    the row for the reader (a row without a comparator, or without events in any arm, only reports the event).
    """
    def pooled(rows):
        rows = [s for s in rows if isinstance(s.get('numAtRisk'), int) and s['numAtRisk'] > 0 and isinstance(s.get('numAffected'), int)]
        return sum(s['numAffected'] for s in rows), sum(s['numAtRisk'] for s in rows), bool(rows)
    da, dn, has_drug = pooled([s for s in stats if s.get('groupId') in drug_arms])
    ca, cn, has_comparator = pooled([s for s in stats if s.get('groupId') not in drug_arms])
    if not has_drug:
        return None, 'not evidence: no arm reported here is identified as receiving the drug'
    drug = f'drug arms {da} of {dn} ({100 * da / dn:.1f}%)'
    if not has_comparator:
        return ('NO_COMPARATOR', f'{drug}; no comparator arm, so this reports the event but is not evidence of an association')
    comparator = f'comparator arms {ca} of {cn} ({100 * ca / cn:.1f}%)'
    if da == 0 and ca == 0:
        return 'NO_EVENTS', f'{drug} vs {comparator}: no events in any arm; not evidence for or against an association'
    if da == 0:
        return 'NO_EVENTS_IN_DRUG_ARMS', f'{drug} vs {comparator}: no events with the drug (Python comparison, no statistical test)'
    if da / dn > ca / cn:
        return 'HIGHER_IN_DRUG_ARMS', f'{drug} vs {comparator}: higher with the drug (Python comparison, no statistical test)'
    return 'NOT_HIGHER_IN_DRUG_ARMS', f'{drug} vs {comparator}: not higher with the drug (Python comparison, no statistical test)'


def _trials(cat, trials, terms):
    if not isinstance(trials, dict):
        return
    search = trials.get('search') or {}
    excluded = [s.get('nct_id') for s in trials.get('studies') or [] if not trial_uses_drug(s, terms)]
    cat.add('C', f'ClinicalTrials.gov search: {trials.get("status")}' + (
        f', {fmt(search.get("total_count"))} trials for {search.get("query")}' + (f' in {search["condition"]}' if search.get('condition') else '')
        if search else '') + (f'; {len(excluded)} retrieved trials do not list the drug as an intervention and are not evidence'
                              if excluded else ''),
        [('/clinical_trial_evidence/search/total_count', search.get('total_count'))] if search else [])
    for i, study in enumerate(trials.get('studies') or []):
        nct = study.get('nct_id')
        if nct in excluded:
            cat.add('C', f'{nct}: "{study.get("title")}"; excluded: its interventions do not include the drug',
                    [(f'/clinical_trial_evidence/studies/{i}/nct_id', nct)], record=nct)
            continue
        rows = study.get('reaction_event_rows') or {}
        n_rows = len(rows.get('seriousEvents') or []) + len(rows.get('otherEvents') or [])
        cat.add('C', f'{nct}: "{study.get("title")}"; {", ".join(study.get("phase") or []) or "phase n/a"}; {study.get("study_status")}; '
                f'results posted: {fmt(study.get("results_available"))}; adverse-event table: {fmt(study.get("adverse_events_available"))}; '
                f'rows naming the reaction: {n_rows}', [(f'/clinical_trial_evidence/studies/{i}/nct_id', nct)], record=nct)
        ae = study.get('adverse_events') or {}
        groups = {g.get('id'): g.get('title') for g in ae.get('eventGroups') or []}
        drug_arms = {g.get('id') for g in ae.get('eventGroups') or []
                     if names_drug(f'{g.get("title") or ""} {g.get("description") or ""}', terms)}
        for kind, label in (('seriousEvents', 'serious'), ('otherEvents', 'other')):
            for index in (rows.get(kind) or [])[:5]:
                event = (ae.get(kind) or [])[index]
                stats = event.get('stats') or []
                arms = '; '.join(f'{groups.get(s.get("groupId"), s.get("groupId"))}'
                                 f'{" (arm receives the drug)" if s.get("groupId") in drug_arms else ""}: '
                                 f'{fmt(s.get("numAffected"))} of {fmt(s.get("numAtRisk"))} affected' for s in stats)
                values = [(f'/clinical_trial_evidence/studies/{i}/adverse_events/{kind}/{index}/stats/{j}/{k}', s.get(k))
                          for j, s in enumerate(stats) for k in ('numAffected', 'numAtRisk')]
                comparison, note = arm_comparison(stats, drug_arms)
                usable = comparison is not None  # the row reports results for an arm that receives the drug
                cat.add('C', f'{nct} {label} adverse event "{event.get("term")}": {arms}; {note}', values, record=nct,
                        evidential=usable, can_support=comparison == 'HIGHER_IN_DRUG_ARMS',
                        topic=comparison)


def build_catalog(source):
    """All evidence items for a source, in a fixed order with stable IDs."""
    cat = Catalog()
    entry = source.get('current') or {}
    derived = source.get('derived') if 'derived' in source else build_derived(entry)
    if entry.get('evidence_profile'):
        _faers_and_tools(cat, entry, derived)
    _pubmed(cat, source.get('literature_evidence'), drug_terms(source), reaction_terms(source))
    _trials(cat, source.get('clinical_trial_evidence'), drug_terms(source))
    return cat.items


def signal_facts(source):
    """Deterministic facts the validator checks statements against."""
    p = (source.get('current') or {}).get('evidence_profile') or {}
    candidate = (source.get('current') or {}).get('candidate_signal') or {}
    k, c = p.get('known_safety') or {}, p.get('class_evidence') or {}
    other = {m.get('drug') for m in c.get('classmates') or []}
    other |= {x.get('co_drug') for x in (p.get('comedication_dependency') or {}).get('co_drugs') or []}
    other.discard(candidate.get('drug'))
    return {'drug': candidate.get('drug'), 'trend': (p.get('temporal_evidence') or {}).get('trend'),
            'n_supporting': c.get('n_supporting'), 'n_evaluable': c.get('n_evaluable'),
            'label_status': k.get('status'), 'broader_status': (k.get('broader_concept') or {}).get('status') if k else None,
            'broader_hlt': (k.get('broader_concept') or {}).get('hlt_name') if k else None,
            'other_drugs': sorted(d for d in other if d)}


def for_role(items, role):
    prefixes = ROLE_PREFIXES[role]
    return [i for i in items if i['id'][0] in prefixes]


def render(items):
    return '\n'.join(f'{i["id"]}: {i["statement"]}' for i in items)
