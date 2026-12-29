"""Deterministic compact views of the Stage 2 profile, from which the evidence catalog is built.

The full Stage 2 profile and external records stay in the stored source; the
catalog draws on the most informative fields selected here.

Paths are preserved: a compact view keeps the original nesting, and a filtered
list becomes an object keyed by each kept item's ORIGINAL index. A JSON Pointer
such as /current/evidence_profile/comedication_dependency/co_drugs/7/case_count
therefore resolves to the same value in the compact view and in the full source,
so the evidence validator needs no mapping.

Values are never rounded or rewritten. The only computed numbers live in the
stored source under /derived, so they stay citable and verifiable.
"""
import re

RECENT_YEARS = 5
MAX_CLASSMATES = 5
MAX_CO_DRUGS = 5
MAX_MATCHES_PER_SECTION = 2
MAX_LABEL_MATCHES = 6
MAX_SENTENCES = 3
LABEL_RANK = {'EXACT': 0, 'MEDDRA_LLT': 1, 'RELATED': 2}


def _pick(record, keys):
    if not isinstance(record, dict):
        return record
    return {k: record[k] for k in keys if k in record}


def _by_index(items, indices, keys=None):
    """Selected list items keyed by original index (as a string)."""
    return {str(i): (_pick(items[i], keys) if keys else items[i]) for i in indices}


def _num(value):
    return value if type(value) in (int, float) else None


# ---------------------------------------------------------------- derived values

def build_derived(entry):
    """Deterministic aggregates stored in the source so agents can cite them."""
    temporal = (entry.get('evidence_profile') or {}).get('temporal_evidence') or {}
    years = temporal.get('by_year') or []
    earlier = years[:-RECENT_YEARS] if len(years) > RECENT_YEARS else []
    derived = {}
    comparisons = _directions(entry.get('evidence_profile') or {})
    if comparisons:
        derived['comparisons'] = comparisons
    if earlier:
        drug = sum(y.get('drug_reports') or 0 for y in earlier)
        cases = sum(y.get('case_reports') or 0 for y in earlier)
        derived['temporal_evidence'] = {'earlier_years_summary': {
            'first_year': earlier[0].get('year'), 'last_year': earlier[-1].get('year'),
            'n_years': len(earlier), 'drug_reports': drug, 'case_reports': cases,
            'case_rate': round(cases / drug, 4) if drug else None}}
    return derived


DIRECTION_FIELDS = (
    ('disease_context', ('advanced_status_documentation_difference',)),
    ('comedication_dependency', ('any_comedication_prevalence_difference',)),
    ('patient_severity', ('severity_differences', 'serious_prevalence_difference')),
    ('patient_severity', ('severity_differences', 'death_prevalence_difference')),
    ('patient_severity', ('severity_differences', 'hospitalization_prevalence_difference')),
)


def _directions(profile):
    """Sign of each case-minus-non-case difference, computed here so agents need not infer it."""
    out = {}
    for tool, keys in DIRECTION_FIELDS:
        value = profile.get(tool)
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if type(value) in (int, float):
            out[keys[-1]] = 'CASES_HIGHER' if value > 0 else 'CASES_LOWER' if value < 0 else 'NO_DIFFERENCE'
    return out


# ---------------------------------------------------------------- current signal

def _temporal(t):
    out = _pick(t, ('persistence_fraction', 'years_with_drug', 'years_with_event', 'trend', 'data_status'))
    if isinstance(t.get('trend_details'), dict):
        out['trend_details'] = _pick(t['trend_details'], (
            'early_period', 'late_period', 'early_case_rate', 'late_case_rate', 'rate_ratio', 'low_count_warning'))
    years = t.get('by_year')
    if isinstance(years, list) and years:
        keep = range(max(0, len(years) - RECENT_YEARS), len(years))
        out['by_year'] = _by_index(years, keep, ('year', 'drug_reports', 'case_reports', 'case_rate'))
    return out


def _class(c):
    out = _pick(c, ('drug_class', 'n_classmates', 'n_evaluable', 'n_supporting', 'support_fraction',
                    'classmate_coverage', 'data_status'))
    mates = c.get('classmates')
    if isinstance(mates, list) and mates:
        order = sorted(range(len(mates)), key=lambda i: (-(_num(mates[i].get('case_count')) or 0), str(mates[i].get('drug'))))
        out['classmates'] = _by_index(mates, order[:MAX_CLASSMATES],
                                      ('drug', 'case_count', 'evidence_status', 'ror_lower_ci'))
    return out


def _disease(d):
    return _pick(d, ('case_advanced_documentation_rate', 'noncase_advanced_documentation_rate',
                     'advanced_status_documentation_difference', 'case_status_coverage',
                     'noncase_status_coverage', 'low_count_warning', 'data_status'))


def _comedication(m):
    out = _pick(m, ('any_comedication_case_prevalence', 'any_comedication_noncase_prevalence',
                    'any_comedication_prevalence_difference', 'data_status'))
    drugs = m.get('co_drugs')
    if isinstance(drugs, list) and drugs:
        # Adequately counted co-drugs first, so rare drugs cannot dominate the view.
        order = sorted(range(len(drugs)), key=lambda i: (
            bool(drugs[i].get('low_count_warning')), -abs(_num(drugs[i].get('prevalence_difference')) or 0),
            -(_num(drugs[i].get('case_count')) or 0), str(drugs[i].get('co_drug'))))
        out['co_drugs'] = _by_index(drugs, order[:MAX_CO_DRUGS], (
            'co_drug', 'case_count', 'noncase_count', 'case_prevalence', 'noncase_prevalence',
            'prevalence_difference', 'low_count_warning'))
    return out


def _severity(s):
    out = _pick(s, ('severity_differences', 'data_status'))
    if isinstance(s.get('seriousness'), dict):
        out['seriousness'] = _pick(s['seriousness'], ('serious_proportion', 'death_proportion', 'hospitalization_proportion'))
    if isinstance(s.get('demographics'), dict):
        out['demographics'] = _pick(s['demographics'], ('age_coverage', 'sex_coverage'))
    return out


def _known_safety(k):
    out = _pick(k, ('status', 'status_unflagged', 'matched_label_sets', 'label_sets_checked'))
    sections = k.get('sections')
    if not isinstance(sections, dict):
        return out
    ranked = []  # (unflagged first, best match type, section order, match order)
    for s_order, (name, section) in enumerate(sections.items()):
        for i, match in enumerate((section or {}).get('matches') or []):
            ranked.append((bool(match.get('context_flags')), LABEL_RANK.get(match.get('match_type'), 9), s_order, i, name))
    ranked.sort()
    kept, per_section = {}, {}
    for *_, i, name in ranked:
        if sum(len(v) for v in kept.values()) >= MAX_LABEL_MATCHES:
            break
        if per_section.get(name, 0) >= MAX_MATCHES_PER_SECTION:
            continue
        per_section[name] = per_section.get(name, 0) + 1
        kept.setdefault(name, []).append(i)
    if kept:
        out['sections'] = {name: {'status': sections[name].get('status'),
                                  'matches': _by_index(sections[name]['matches'], sorted(idx),
                                                       ('match_type', 'matched_text', 'snippet', 'context_flags'))}
                           for name, idx in kept.items()}
    return out


TOOLS = (('temporal_evidence', _temporal), ('class_evidence', _class), ('disease_context', _disease),
         ('comedication_dependency', _comedication), ('patient_severity', _severity), ('known_safety', _known_safety))


def build_compact_evidence(entry):
    """The current signal's compact view (paths identical to the full entry)."""
    candidate = entry.get('candidate_signal') or {}
    profile = entry.get('evidence_profile') or {}
    compact = {'candidate_signal': _pick(candidate, ('drug', 'drug_class', 'reaction', 'cohort', 'meddra_soc')),
               'evidence_profile': {}}
    if 'signal_id' in entry:
        compact = {'signal_id': entry['signal_id'], **compact}
    if isinstance(profile.get('statistical_signal'), dict):
        compact['evidence_profile']['statistical_signal'] = _pick(profile['statistical_signal'], (
            'a', 'ror', 'ror_lower_ci', 'ror_upper_ci', 'prr', 'ebgm05'))
    for name, fn in TOOLS:
        if name in profile:
            compact['evidence_profile'][name] = fn(profile[name]) if isinstance(profile[name], dict) else profile[name]
    return compact


# ---------------------------------------------------------------- external records

def relevant_sentences(text, terms, limit=MAX_SENTENCES):
    """Exact abstract sentences that mention a search term (stored, so citable)."""
    if not text:
        return []
    folded = [t.casefold() for t in terms if t]
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]
    return [s for s in sentences if any(t in s.casefold() for t in folded)][:limit]
