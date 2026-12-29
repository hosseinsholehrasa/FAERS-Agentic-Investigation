"""Stage 3 result files for the two-agent design: per-signal records, CSV tables, metrics and an HTML report.

    python -m signal_agent.stage3_agent.report OUT_DIR qwen3.5:9b=RESULTS.json [MORE_MODEL=RESULTS.json ...]

Everything is read from finished results files; nothing here calls a model or changes a result.
Agent 1 writes one integrated finding per signal from the six Stage 2 tools; Agent 2 assesses its core
drug-reaction association and each tool component against PubMed and ClinicalTrials.gov; Python checks
every statement and computes every count here. "Validated" means a statement passed the automated
evidence checks; it is not clinical or scientific confirmation, which needs expert review.
"""
import argparse
import csv
import html
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

from .schemas import ASSESSED, COMPONENTS, EVALUATION_CATEGORIES, TOOL_LABELS, TOOLS

CATEGORIES = (*EVALUATION_CATEGORIES, 'NOT_VALIDATED')
CATEGORY_LABELS = {'SUPPORTED': 'Supported', 'NOT_EVALUABLE': 'Not evaluable',
                   'NOT_FOUND': 'Not found', 'NOT_VALIDATED': 'Assessment not validated'}
FINDINGS_LABEL = {'COMPLETE': 'ALL_STATEMENTS_VALIDATED', 'PARTIAL': 'SOME_STATEMENTS_NOT_VALIDATED'}
NOT_EVALUABLE_LIKE = ('NOT_EVALUABLE', 'NOT_FOUND', 'NOT_VALIDATED')
SIGNAL_LEVELS = (
    ('SUPPORTED_COMPONENTS', 'Supported components', 'At least one supported tool component'),
    ('NO_SUPPORTED_COMPONENTS', 'No supported components', 'No tool component supported by external evidence'),
    ('EXTERNAL_NOT_ASSESSED', 'External evidence not assessed', 'External retrieval was disabled for this run'),
)
DEFINITIONS = [
    ('Integrated finding (Agent 1)', 'One detailed finding per signal with eight components: statistics, one per Stage 2 '
     'tool and an integrated interpretation. Python checks that every number matches a cited item, that each tool '
     'component cites that tool\'s evidence and names the classmates and co-medications the tool reports, and that no '
     'statement contradicts a tool output or states a cause as fact.'),
    ('Core association', 'Agent 2\'s assessment of whether external evidence corroborates the drug-reaction association itself.'),
    ('Supported', 'External evidence supports the finding or a relevant part of its broader clinical interpretation. '
     'Python requires a cited abstract sentence naming the reaction in an article about the drug, or a trial row '
     'reporting it in drug arms; for drug class and comedication the cited evidence must also name a classmate or '
     'co-drug the tool reports. Related clinical evidence never verifies FAERS-specific numbers.'),
    ('Not evaluable', 'External resources were retrieved, but the evidence is insufficient or unsuitable for a meaningful '
     'assessment (Python requires a cited record); also used when Agent 1\'s claim itself failed validation.'),
    ('Not found', 'No relevant external resources were retrieved. It never means the association does not exist.'),
    ('Assessment not validated', 'Agent 2\'s assessment failed a check even after its retry; it is counted in no category.'),
    ('Validated investigation', 'Agents 1 and 2 produced checked output; failed statements are excluded and listed. Every '
     'investigation runs in full. Failed = Agent 1 or Agent 2 produced no usable output even after its retry.'),
    ('Scope', 'Categories describe external corroboration, not causality. All checks are automated; none is clinical '
     'confirmation.'),
]


def _get(data, *keys):
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data


def _mean(values):
    return round(mean(values), 1) if values else None


def status_of(result):
    """(validation_status, completeness); a crashed signal is NOT_EVALUATED."""
    if result.get('status') == 'NOT_EVALUATED':
        return 'NOT_EVALUATED', None
    return result.get('validation_status') or 'FAILED', result.get('completeness')


def _wall_seconds(result):
    m = result.get('execution_metadata') or {}
    try:
        return (datetime.fromisoformat(m['completed_at']) - datetime.fromisoformat(m['started_at'])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def signal_level(categories, external_assessed=True):
    """One category per signal from its six tool components."""
    if not external_assessed:
        return 'EXTERNAL_NOT_ASSESSED'
    return 'SUPPORTED_COMPONENTS' if 'SUPPORTED' in categories else 'NO_SUPPORTED_COMPONENTS'


def investigation(result, model):
    """One signal: the integrated finding, the claim assessments with their sources, and Python's record."""
    source = result.get('source') or {}
    c = _get(source, 'current', 'candidate_signal') or {}
    stats = _get(source, 'current', 'evidence_profile', 'statistical_signal') or {}
    agents = result.get('agent_results') or {}
    finding, assessments = agents.get('signal_analysis') or {}, agents.get('external_evidence') or {}
    record = result.get('evaluation_summary') or {}
    catalog = {i['id']: i for i in result.get('evidence_catalog') or []}
    validation = result.get('validation') or {}
    claims = {}
    for claim in ASSESSED:
        assessment = assessments.get(claim) if isinstance(assessments.get(claim), dict) else None
        cited = (assessment or {}).get('rationale', {}).get('evidence_ids', [])
        category = (record.get('core_association') if claim == 'core_association' else _get(record, 'tools', claim)) or {}
        claims[claim] = {'category': category.get('category') or 'NOT_VALIDATED',
                         'rationale': (assessment or {}).get('rationale', {}).get('text'),
                         'sources': [{'id': i, 'statement': catalog[i]['statement']} for i in cited
                                     if i in catalog and i[0] in 'PC' and catalog[i].get('record')]}
    status, completeness = status_of(result)
    external_assessed = any((source.get(k) or {}).get('status') not in (None, 'DISABLED')
                            for k in ('literature_evidence', 'clinical_trial_evidence'))
    tool_categories = [claims[t]['category'] for t in TOOLS]
    gaps = assessments.get('evidence_gaps')
    return {
        'model': model, 'signal_id': result.get('signal_id'), 'drug': c.get('drug'), 'reaction': c.get('reaction'),
        'cohort': c.get('cohort'), 'statistical_signal': {k: stats.get(k, c.get(k)) for k in ('a', 'ror', 'prr', 'ebgm05')},
        'finding': {k: (finding.get(k) or {}).get('text') if isinstance(finding.get(k), dict) else None for k in COMPONENTS},
        'claims': claims, 'core_category': claims['core_association']['category'],
        'evidence_gaps': gaps.get('text') if isinstance(gaps, dict) else None,
        'validation_status': status, 'completeness': completeness, 'not_evaluated_reason': result.get('error'),
        'not_validated': validation.get('rejected_findings_detail', []),
        'external_assessed': external_assessed,
        'supported_components': sum(c == 'SUPPORTED' for c in tool_categories),
        'assessable_components': sum(c not in NOT_EVALUABLE_LIKE for c in tool_categories),
        'signal_level': signal_level(tool_categories, external_assessed) if status != 'NOT_EVALUATED' else None,
        'relevant_pubmed': any(i.get('evidential') and i['id'][0] == 'P' for i in catalog.values()),
        'relevant_trials': any(i.get('evidential') and i['id'][0] == 'C' for i in catalog.values()),
        'llm_calls': len(result.get('trace') or []),
        'tokens': sum((t.get('prompt_tokens') or 0) + (t.get('completion_tokens') or 0) for t in result.get('trace') or []),
        'runtime_seconds': _wall_seconds(result),
        'expert_review': 'NOT_REVIEWED',
    }


def final_summary(investigations):
    """Headline numbers: reliability, the core association, the per-component table, signal levels and efficiency."""
    n = len(investigations)
    done = [i for i in investigations if i['validation_status'] != 'NOT_EVALUATED']
    per_tool = {t: {c: sum(i['claims'][t]['category'] == c for i in done) for c in CATEGORIES} for t in TOOLS}
    totals = {c: sum(per_tool[t][c] for t in TOOLS) for c in CATEGORIES}
    assessable = totals['SUPPORTED']  # components external evidence supported
    corroborated = [i for i in done if i['signal_level'] == 'SUPPORTED_COMPONENTS']
    return {
        'n': n, 'evaluated_signals': len(done),
        'validated': sum(i['validation_status'] == 'VALIDATED' for i in investigations),
        'all_statements_validated': sum(i['validation_status'] == 'VALIDATED' and i['completeness'] == 'COMPLETE' for i in investigations),
        'some_statements_not_validated': sum(i['validation_status'] == 'VALIDATED' and i['completeness'] != 'COMPLETE' for i in investigations),
        'failed': sum(i['validation_status'] == 'FAILED' for i in investigations),
        'not_evaluated': sum(i['validation_status'] == 'NOT_EVALUATED' for i in investigations),
        'finding_components': len(done) * len(COMPONENTS),
        'finding_components_validated': sum(i['finding'][k] is not None for i in done for k in COMPONENTS),
        'core_association': {c: sum(i['core_category'] == c for i in done) for c in CATEGORIES},
        'per_tool': per_tool, 'totals': totals, 'assessable_components': assessable,
        'supported_among_assessable_pct': round(100 * totals['SUPPORTED'] / assessable, 1) if assessable else None,
        'signal_levels': {key: sum(i['signal_level'] == key for i in done) for key, _, _ in SIGNAL_LEVELS},
        'signal_level_components': {key: {'mean_supported': _mean([i['supported_components'] for i in done if i['signal_level'] == key]),
                                          'mean_assessable': _mean([i['assessable_components'] for i in done if i['signal_level'] == key])}
                                    for key, _, _ in SIGNAL_LEVELS},
        # A corroborated signal may rest on one supported component while the others are not evaluable.
        'supported_components_distribution': {k: sum(i['supported_components'] == k for i in done) for k in range(len(TOOLS) + 1)},
        'corroborated_on_one_component': sum(i['supported_components'] == 1 for i in corroborated),
        # Cumulative: signals with at least k supported tool components (k = 1 is the corroborated level above).
        'signals_with_at_least': {k: sum(i['supported_components'] >= k for i in done) for k in (1, 2, 3)},
        'corroborated_signals': len(corroborated),
        'signals_with_relevant_pubmed': sum(i['relevant_pubmed'] for i in done),
        'signals_with_relevant_trials': sum(i['relevant_trials'] for i in done),
        'mean_llm_calls': _mean([i['llm_calls'] for i in done]), 'mean_tokens': _mean([i['tokens'] for i in done]),
        'mean_runtime_seconds': _mean([i['runtime_seconds'] for i in done if i['runtime_seconds'] is not None]),
        'not_validated_reasons': dict(Counter(r['error_code'] for i in investigations for r in i['not_validated'])),
    }


SIGNAL_COLUMNS = ('model', 'signal_id', 'drug', 'reaction', 'cohort', 'case_count', 'ror', 'validation_status', 'statements_status',
                  'core_association', *TOOLS, 'signal_level', 'supported_components', 'assessable_components',
                  'relevant_pubmed', 'relevant_trials', 'llm_calls', 'tokens', 'runtime_seconds', 'evidence_gaps')
CLAIM_COLUMNS = ('model', 'signal_id', 'drug', 'reaction', 'claim', 'agent1_text', 'assessment', 'rationale', 'sources')


def signal_row(i):
    s = i['statistical_signal']
    return {'model': i['model'], 'signal_id': i['signal_id'], 'drug': i['drug'], 'reaction': i['reaction'], 'cohort': i['cohort'],
            'case_count': s.get('a'), 'ror': s.get('ror'), 'validation_status': i['validation_status'],
            'statements_status': FINDINGS_LABEL.get(i['completeness'], i['completeness']), 'core_association': i['core_category'],
            **{t: i['claims'][t]['category'] for t in TOOLS}, 'signal_level': i['signal_level'],
            'supported_components': i['supported_components'], 'assessable_components': i['assessable_components'],
            'relevant_pubmed': i['relevant_pubmed'], 'relevant_trials': i['relevant_trials'], 'llm_calls': i['llm_calls'],
            'tokens': i['tokens'], 'runtime_seconds': i['runtime_seconds'], 'evidence_gaps': i['evidence_gaps']}


def claim_rows(i):
    for claim in ASSESSED:
        v = i['claims'][claim]
        text = i['finding']['statistical_signal' if claim == 'core_association' else claim]
        yield {'model': i['model'], 'signal_id': i['signal_id'], 'drug': i['drug'], 'reaction': i['reaction'],
               'claim': TOOL_LABELS[claim], 'agent1_text': text, 'assessment': v['category'], 'rationale': v['rationale'],
               'sources': ' | '.join(f'{x["id"]}: {x["statement"]}' for x in v['sources'])}


def render_html(by_model, summaries):
    e = lambda v: html.escape('' if v is None else str(v))
    parts = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Stage 3 external corroboration results</title>',
             '<style>body{font:14px/1.5 system-ui,sans-serif;max-width:1150px;margin:2rem auto;padding:0 1rem;color:#1b1b1b}'
             'table{border-collapse:collapse;margin:.5rem 0 1.5rem}th,td{border:1px solid #d9d9d4;padding:.3rem .6rem;text-align:left;vertical-align:top}'
             'th{background:#f4f4f1}td.n{text-align:right}.s{color:#5a5955}details{margin:.4rem 0}summary{cursor:pointer;font-weight:600}'
             '.VALIDATED,.SUPPORTED{color:#0a6b0a}.NOT_EVALUATED{color:#9a5b00}.FAILED{color:#b42323}'
             '.NOT_EVALUABLE,.NOT_FOUND,.NOT_VALIDATED{color:#5a5955}</style></head><body>',
             '<h1>Stage 3: external corroboration of the integrated six-tool findings</h1>',
             '<p class="s">Agent 1 writes one integrated finding per signal from the six Stage 2 tools; Agent 2 assesses its '
             'core drug-reaction association and each tool component against PubMed and ClinicalTrials.gov; Python checks '
             'every statement and computes every number below. Categories describe external corroboration, not causality, '
             'and have not been expert-reviewed.</p>']
    for m, f in summaries.items():
        k = f['evaluated_signals']
        pct = lambda count, d=k: f'{round(100 * count / d)}% ({count})' if d else '—'
        shown = [c for c in CATEGORIES if c != 'NOT_VALIDATED' or f['totals']['NOT_VALIDATED'] or f['core_association']['NOT_VALIDATED']]
        parts.append(f'<h2>Main results ({e(m)}, {k} signals)</h2>')
        parts.append('<h3>Core drug-reaction association</h3><table><tr><th>Assessment</th><th>Signals</th></tr>'
                     + ''.join(f'<tr><th class="{c}">{e(CATEGORY_LABELS[c])}</th><td class="n">{pct(f["core_association"][c])}</td></tr>'
                               for c in shown) + '</table>')
        parts.append(f'<h3>Tool components</h3><p class="s">Share of the {k} components per tool in each category (count in '
                     'brackets); each row adds up to 100%. Not found and not evaluable are their own categories and never '
                     'count as support.</p><table><tr><th>Tool</th>'
                     + ''.join(f'<th>{e(CATEGORY_LABELS[c])}</th>' for c in shown) + '</tr>'
                     + ''.join(f'<tr><th>{e(TOOL_LABELS[t])}</th>' + ''.join(f'<td class="n">{pct(f["per_tool"][t][c])}</td>' for c in shown)
                               + '</tr>' for t in TOOLS) + '</table>')
        levels = [row for row in SIGNAL_LEVELS if row[0] != 'EXTERNAL_NOT_ASSESSED' or f['signal_levels'][row[0]]]
        parts.append(f'<h3>Signal-level results from the tool components ({k} signals)</h3><table><tr><th>Category</th>'
                     '<th>Definition</th><th>Signals</th><th>Supported components per signal (mean)</th></tr>'
                     + ''.join(f'<tr><th>{e(label)}</th><td>{e(definition)}</td><td class="n">{pct(f["signal_levels"][key])}</td>'
                               f'<td class="n">{e(f["signal_level_components"][key]["mean_supported"]) or "—"}</td></tr>'
                               for key, label, definition in levels)
                     + f'</table><p class="s"><b>Supported components: {f["assessable_components"]} of {6 * k}</b>. '
                     'Each signal is in exactly one category. '
                     f'<b>{f["corroborated_on_one_component"]} of {f["corroborated_signals"]} corroborated signals rest on a '
                     'single supported component</b>; the other components may all be not found or not evaluable.</p>')
        parts.append('<table><tr><th>Signals with at least</th><th>Signals</th></tr>'
                     + ''.join(f'<tr><th>{k} supported tool component{"s" if k > 1 else ""}</th>'
                               f'<td class="n">{pct(f["signals_with_at_least"][k])}</td></tr>' for k in (1, 2, 3))
                     + '</table>')
        dist = f['supported_components_distribution']
        parts.append('<table><tr><th>Supported tool components (of 6)</th>' + ''.join(f'<th>{n}</th>' for n in dist)
                     + '</tr><tr><th>Signals</th>' + ''.join(f'<td class="n">{dist[n]}</td>' for n in dist) + '</tr></table>')
        tokens = f'{f["mean_tokens"]:,.0f}' if f['mean_tokens'] is not None else '—'
        parts.append('<h3>Computational efficiency</h3><table>'
                     f'<tr><th>Average LLM calls per signal</th><td>{e(f["mean_llm_calls"])}</td></tr>'
                     f'<tr><th>Average tokens per signal (input + output)</th><td>{e(tokens)}</td></tr>'
                     f'<tr><th>Average runtime per signal</th><td>{e(f["mean_runtime_seconds"])} seconds</td></tr></table>')

        def of(key, d=None):
            d = f['n'] if d is None else d
            return f'{f[key]} / {d} ({round(100 * f[key] / d)}%)' if d else '—'
        rows = [('Investigation reliability', 'Validated investigations', of('validated')),
                ('', '… all statements validated', of('all_statements_validated')),
                ('', '… some statements not validated', of('some_statements_not_validated')),
                ('', 'Failed investigations (Agent 1 or 2 output unusable)', of('failed'))]
        if f['not_evaluated']:
            rows.append(('', 'Not evaluated (run error)', of('not_evaluated')))
        rows += [('Integrated finding', 'Components validated (Agent 1)', of('finding_components_validated', f['finding_components'])),
                 ('External corroboration', 'Supported among assessable tool components',
                  f'{f["totals"]["SUPPORTED"]} / {f["assessable_components"]} ({e(f["supported_among_assessable_pct"])}%)'
                  if f['assessable_components'] else '—'),
                 ('Evidence coverage', 'Signals with relevant PubMed evidence', of('signals_with_relevant_pubmed', k)),
                 ('', 'Signals with relevant clinical-trial evidence', of('signals_with_relevant_trials', k)),
                 ('Not validated', 'Reasons', ', '.join(f'{c} {v}' for c, v in sorted(f['not_validated_reasons'].items())) or '—')]
        parts.append(f'<h2>Details ({e(m)}, N={f["n"]})</h2><table><tr><th>Category</th><th>Measure</th><th>Result</th></tr>'
                     + ''.join(f'<tr><th>{e(a)}</th><td>{e(b)}</td><td>{e(c)}</td></tr>' for a, b, c in rows) + '</table>')
    parts.append('<h3>Definitions</h3><dl>' + ''.join(f'<dt><b>{e(t)}</b></dt><dd>{e(d)}</dd>' for t, d in DEFINITIONS) + '</dl>')
    for m, items in by_model.items():
        parts.append(f'<h2>Signals ({e(m)})</h2><table><tr><th>Signal</th><th>Investigation</th><th>Core association</th>'
                     + ''.join(f'<th>{e(TOOL_LABELS[t].split(" ", 2)[-1])}</th>' for t in TOOLS) + '</tr>')
        for i in items:
            parts.append(f'<tr><td>{e(i["drug"])} — {e(i["reaction"])}</td><td class="{e(i["validation_status"])}">'
                         f'{e(i["validation_status"])}</td>'
                         + ''.join(f'<td class="{e(i["claims"][a]["category"])}">{e(CATEGORY_LABELS[i["claims"][a]["category"]])}</td>'
                                   for a in ASSESSED) + '</tr>')
        parts.append('</table>')
        for i in items:
            s = i['statistical_signal']
            components = ''.join(f'<tr><th>{e(TOOL_LABELS[c])}</th><td>{e(i["finding"][c] or "not validated")}</td></tr>'
                                 for c in COMPONENTS)
            assessed = ''.join(
                f'<tr><th>{e(TOOL_LABELS[a])}</th><td class="{e(v["category"])}">{e(CATEGORY_LABELS[v["category"]])}</td>'
                f'<td>{e(v["rationale"] or "")}' + ''.join(f'<br><span class="s">{e(x["id"])}: {e(x["statement"][:400])}</span>'
                                                          for x in v['sources']) + '</td></tr>'
                for a, v in i['claims'].items())
            rejected = ''.join(f'<li>{e(r["finding_path"])}: {e(r["error_code"])}: {e(r["error_detail"])}</li>' for r in i['not_validated'])
            parts.append(
                f'<details><summary>{e(i["drug"])} — {e(i["reaction"])} '
                f'<span class="{e(i["core_category"])}">core association: {e(CATEGORY_LABELS[i["core_category"]])}</span></summary>'
                f'<p>Cases {e(s.get("a"))} · ROR {e(round(s["ror"], 2) if s.get("ror") else None)} · '
                f'PRR {e(round(s["prr"], 2) if s.get("prr") else None)} · EBGM05 {e(round(s["ebgm05"], 2) if s.get("ebgm05") else None)}</p>'
                f'<h4>Integrated finding (Agent 1)</h4><table>{components}</table>'
                f'<h4>External assessment (Agent 2)</h4><table><tr><th>Claim</th><th>Assessment</th><th>Explanation and evidence</th></tr>'
                f'{assessed}</table><p><b>Evidence gaps:</b> {e(i["evidence_gaps"] or "not validated")}</p>'
                + (f'<p class="s">Not validated (failed an automated check; not shown to be false):</p><ul class="s">{rejected}</ul>'
                   if rejected else '') + '</details>')
    parts.append('</body></html>')
    return ''.join(parts)


def build(out_dir, runs):
    out_dir.mkdir(parents=True, exist_ok=True)
    by_model, summaries, records = {}, {}, []
    for model, path in runs:
        results = [r for r in json.loads(Path(path).read_text()) if 'signal_id' in r]
        found = [investigation(r, model) for r in results]
        by_model[model], records = found, records + found
        summaries[model] = {**final_summary(found), 'results_file': str(path)}
    (out_dir / 'signal_investigations.json').write_text(json.dumps(records, indent=2, allow_nan=False))
    for name, columns, rows in (('signal_summary.csv', SIGNAL_COLUMNS, [signal_row(i) for i in records]),
                                ('claim_assessments.csv', CLAIM_COLUMNS, [r for i in records for r in claim_rows(i)])):
        with open(out_dir / name, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / 'pilot_metrics.json').write_text(json.dumps({'models': summaries}, indent=2))
    (out_dir / 'scientific_results.html').write_text(render_html(by_model, summaries))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('runs', nargs='+', metavar='MODEL=RESULTS.json')
    args = parser.parse_args()
    runs = []
    for item in args.runs:
        model, sep, path = item.partition('=')
        if not sep:
            parser.error('Give each results file as MODEL=PATH')
        runs.append((model, Path(path)))
    print(json.dumps(build(args.out_dir, runs), indent=2))


if __name__ == '__main__':
    main()
