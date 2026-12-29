"""Strict LLM contracts and deterministic, finding-level validation against numbered evidence.

Agents cite evidence by ID (E3, P2, C5) from a catalog Python builds from the source
(evidence_catalog.py). Python checks each finding on its own: its IDs exist for that
agent, every number it states matches a cited item, cited PMIDs/NCT IDs are cited by
their own record, and the two safety classifications follow their scope rules. Valid
findings are kept, invalid ones set aside with an error code.
"""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Record(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Finding(Record):
    text: str = Field(min_length=1, max_length=1500)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)
    auto_cited_ids: list[str] = Field(default_factory=list)  # set by the validator, never trusted from the model


# The six Stage 2 tools. Agent 1 writes one integrated finding per signal with a component per tool (plus the
# statistics and an integrated interpretation); Agent 2 assesses the core association and each tool component.
TOOLS = ('temporal', 'drug_class', 'disease_context', 'comedication', 'severity', 'known_safety')
COMPONENTS = ('statistical_signal', *TOOLS, 'integrated_interpretation')
TOOL_LABELS = {'statistical_signal': 'Statistical signal', 'temporal': 'Tool 1 temporal', 'drug_class': 'Tool 2 drug class',
               'disease_context': 'Tool 3 disease context', 'comedication': 'Tool 4 comedication',
               'severity': 'Tool 5 patient severity', 'known_safety': 'Tool 6 known safety',
               'integrated_interpretation': 'Integrated interpretation', 'core_association': 'Core drug-reaction association'}
COMPONENT_DESCRIPTIONS = {
    'statistical_signal': 'Case count, ROR with 95% CI, PRR and EBGM05',
    'temporal': 'First and last reporting years, years with reports, persistence, early versus late reporting rates, '
                'trend direction and the relevant yearly counts',
    'drug_class': 'Drug-class name, the specific classmate drugs with their case counts and ROR lower bounds, and how many '
                  'classmates show a similar signal',
    'disease_context': 'Advanced-disease documentation rates in cases versus non-cases, the difference and data coverage',
    'comedication': 'The important co-medications by name, with case and non-case counts, prevalences and differences',
    'severity': 'Serious outcome, death and hospitalisation proportions in cases versus non-cases, with counts where available',
    'known_safety': 'FDA label match status, the matched terminology and label section, and the relevant excerpt',
    'integrated_interpretation': 'What the six tools show together, what complicates attribution, and the main limitations'}
# Evidence-profile blocks each component must cite (see evidence_catalog paths).
TOOL_SOURCES = {'statistical_signal': ('statistical_signal',), 'temporal': ('temporal_evidence',),
                'drug_class': ('class_evidence',), 'disease_context': ('disease_context',),
                'comedication': ('comedication_dependency',), 'severity': ('patient_severity',), 'known_safety': ('known_safety',)}
EVALUATION_CATEGORIES = ('SUPPORTED', 'NOT_EVALUABLE', 'NOT_FOUND')
ASSESSED = ('core_association', *TOOLS)


class Evaluation(Record):
    """Agent 2: how PubMed and ClinicalTrials.gov evidence bears on one claim of the integrated finding."""
    category: Literal['SUPPORTED', 'NOT_EVALUABLE', 'NOT_FOUND']
    rationale: Finding


class SignalAnalysis(Record):
    """Agent 1: one detailed integrated finding per signal, built from all six tools."""
    statistical_signal: Finding = Field(description=COMPONENT_DESCRIPTIONS['statistical_signal'])
    temporal: Finding = Field(description=COMPONENT_DESCRIPTIONS['temporal'])
    drug_class: Finding = Field(description=COMPONENT_DESCRIPTIONS['drug_class'])
    disease_context: Finding = Field(description=COMPONENT_DESCRIPTIONS['disease_context'])
    comedication: Finding = Field(description=COMPONENT_DESCRIPTIONS['comedication'])
    severity: Finding = Field(description=COMPONENT_DESCRIPTIONS['severity'])
    known_safety: Finding = Field(description=COMPONENT_DESCRIPTIONS['known_safety'])
    integrated_interpretation: Finding = Field(description=COMPONENT_DESCRIPTIONS['integrated_interpretation'])


class ExternalAnalysis(Record):
    """Agent 2: claim-level external assessment of Agent 1's integrated finding."""
    core_association: Evaluation = Field(description='Does external evidence corroborate the drug-reaction association itself?')
    temporal: Evaluation
    drug_class: Evaluation
    disease_context: Evaluation
    comedication: Evaluation
    severity: Evaluation
    known_safety: Evaluation
    evidence_gaps: Finding = Field(description='What remains unknown and what evidence would be needed')


class FindingRepair(Record):
    finding_path: str = Field(min_length=1)
    finding: Finding | Evaluation | None


class RepairResponse(Record):
    """Targeted retry: corrected versions of rejected findings only (null withdraws one)."""
    findings: list[FindingRepair] = Field(default_factory=list)


# ------------------------------------------------------------------ numbers in text

# A full stop after a number ends the sentence; only '.digit' continues the number.
NUMBERS = re.compile(r'(?<![\w.,])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\w|\.\d|,\d)')
# Quantities in prose: hyphenated names (COVID-19, IL-6) are not quantities, and a
# trailing %/percent/percentage points marks a proportion written as a percentage.
CLAIMS = re.compile(r'(?<![\w.,])(?<![A-Za-z]-)([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)(?!\w|\.\d|,\d)'
                    r'(\s*(?:%|percent\b|per cent\b|percentage points?\b))?', re.I)
# Labels, not quantities: "Tool 6", "phase 3", "grade 2", "type 2", "95% CI", and evidence IDs.
LABELS = re.compile(r'\b(?:tools?|phases?|grades?|stages?|types?|tiers?|classes?|steps?)\s+\d+(?:\s*(?:/|and|or|-|to)\s*\d+)*\b'
                    r'|\b\d{2}(?:\.\d)?\s*%\s*(?:CI|confidence)\b|\b[EPC]\d+\b', re.I)
# List markers ("(3) Inability to ...", "2) ...") are not quantities.
ENUMERATOR = re.compile(r'\(\d{1,2}\)|(?:^|(?<=[.;:]\s))\d{1,2}\)(?=\s)')
YEAR = re.compile(r'(?:19[5-9]\d|20[0-4]\d)')
IDENTIFIERS = re.compile(r'\bNCT\d{8}\b|\bPMID\s*:?\s*\d+\b', re.I)


def claims(text):
    """Numeric claims in prose as (number text, written as a percentage)."""
    found = [(m.group(1).replace(',', ''), bool(m.group(2))) for m in CLAIMS.finditer(LABELS.sub(' ', ENUMERATOR.sub(' ', text)))]
    return [(n, pct) for n, pct in found if pct or not YEAR.fullmatch(n.lstrip('+-'))]  # years are not quantities


def supported(number, percent, values):
    """A written number matches a value exactly, rounded or as a percentage.

    Rounding is to the decimals actually written (2.35 for 2.3456; 23% or 23.4% for
    0.2341); the sign may be dropped ("15 points lower" for -0.15). A whole number
    only stands for a non-integer value of at least 10, so "2" cannot cite 2.35.
    """
    n = abs(float(number))
    decimals = len(number.split('.')[1]) if '.' in number and 'e' not in number.lower() else 0
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    for value in values:
        for candidate in ((value * 100, value) if percent else (value,)):
            c = abs(candidate)
            if abs(n - c) <= tolerance and (n == c or decimals > 0 or c >= 10 or float(c).is_integer()):
                return True
    return False


def item_numbers(item):
    """Every number an evidence item states: its raw values and the numbers in its statement."""
    numbers = [float(v) for v in item.get('values', []) if type(v) in (int, float)]
    text = IDENTIFIERS.sub(' ', LABELS.sub(' ', item['statement']))  # PMIDs and NCT IDs are labels, not quantities
    return numbers + [float(n.replace(',', '')) for n in NUMBERS.findall(text)]


# ------------------------------------------------------------------ checks

def resolve(source, path):
    """JSON Pointer lookup (used for the catalog's own paths and stored records)."""
    if not isinstance(path, str) or not path.startswith('/'):
        raise ValueError('Expected absolute JSON Pointer')
    value = source
    for raw in path[1:].split('/'):
        if re.search(r'~(?![01])', raw):
            raise ValueError('Invalid JSON Pointer escape')
        token = raw.replace('~1', '/').replace('~0', '~')
        if isinstance(value, list):
            if not re.fullmatch(r'0|[1-9]\d*', token):
                raise ValueError('Expected canonical nonnegative array index')
            value = value[int(token)]
        else:
            value = value[token]
    return value


class EvidenceValidationError(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


CODE_FLAGS = {
    'UNKNOWN_EVIDENCE_ID': 'evidence_ids_valid',
    'UNCITED_NUMBER': 'numeric_claims_valid',
    'UNCITED_IDENTIFIER': 'source_attribution_valid',
    'OUT_OF_SCOPE_EVIDENCE': 'classification_valid',
    'EXTERNAL_EVIDENCE_NOT_CITED': 'classification_valid',
    'NOT_FOUND_REQUIRED': 'classification_valid',
    'NOT_COMPONENT_SPECIFIC': 'classification_valid',
    'NOT_EVALUABLE_REQUIRED': 'classification_valid',
    'NOT_SPECIFIC': 'consistency_valid',
    'CONTRADICTS_EVIDENCE': 'consistency_valid',
    'UNSUPPORTED_EXPLANATION': 'explanations_valid',
}
REPORT_KEYS = ('schema_valid', 'evidence_ids_valid', 'numeric_claims_valid', 'source_attribution_valid', 'classification_valid',
               'consistency_valid', 'explanations_valid')
# Fields that must pass for an investigation to count as VALIDATED.
REQUIRED_FIELDS = set()  # failed components are excluded and counted; none decides the status alone


MENTION = re.compile(r'\b([EPC])(\d+)(?:\s*(?:-|–|to)\s*\1?(\d+))?\b')


def mentioned_ids(text):
    """Evidence IDs named in prose, with ranges such as E1-E4 expanded."""
    ids = []
    for prefix, first, last in MENTION.findall(text):
        lo, hi = int(first), int(last or first)
        ids += [f'{prefix}{n}' for n in range(lo, min(hi, lo + 30) + 1)] if hi >= lo else [f'{prefix}{lo}']
    return list(dict.fromkeys(ids))


MAX_WITH_AUTO = 16  # the model cites at most 8 items; Python may attach more that the text names or quotes


def check_finding(finding, by_id, restated=()):
    """Problems of one finding as (code, detail). May add auto-cited IDs to the finding.

    restated: ID prefixes of items the agent restates rather than cites (Agent 2 and the FAERS E items): a
    number stated by several of them is auto-cited to the first, since it only repeats the assessed claim.
    """
    problems = []
    for mentioned in mentioned_ids(finding.text):
        # An ID named in the text counts as cited: it must exist and is checked like the others.
        if mentioned in by_id and mentioned not in finding.evidence_ids and len(finding.evidence_ids) < MAX_WITH_AUTO:
            finding.evidence_ids.append(mentioned)
            finding.auto_cited_ids.append(mentioned)
        elif mentioned not in by_id and mentioned not in finding.evidence_ids:
            finding.evidence_ids.append(mentioned)  # reported as unknown below
    unknown = [i for i in finding.evidence_ids if i not in by_id]
    if unknown:
        problems.append(('UNKNOWN_EVIDENCE_ID', f'Not in your evidence list: {", ".join(unknown)}'))
    cited = [by_id[i] for i in dict.fromkeys(finding.evidence_ids) if i in by_id]
    for identifier in IDENTIFIERS.findall(finding.text):
        wanted = re.sub(r'^PMID\s*:?\s*', 'PMID ', identifier.upper())
        if not any(item.get('record', '').upper() == wanted for item in cited):
            hint = [i['id'] for i in by_id.values() if i.get('record', '').upper() == wanted][:2]
            if hint and len(finding.evidence_ids) < MAX_WITH_AUTO:
                # The record's first item is its summary (trial or article): cite it, marked as added by Python.
                finding.evidence_ids.append(hint[0])
                finding.auto_cited_ids.append(hint[0])
                cited.append(by_id[hint[0]])
                continue
            problems.append(('UNCITED_IDENTIFIER', f'{identifier} must be cited by its own evidence item'
                             + (f' ({", ".join(hint)})' if hint else ' (not in your evidence list)')))
    values = [v for item in cited for v in item_numbers(item)]
    missing = [(n, pct) for n, pct in claims(IDENTIFIERS.sub(' ', finding.text)) if not supported(n, pct, values)]
    hints = []
    for number, pct in list(dict.fromkeys(missing)):
        matches = [i['id'] for i in by_id.values() if supported(number, pct, item_numbers(i))]
        if restated and matches and all(m[0] in restated for m in matches):
            matches = matches[:1]
        if len(matches) == 1 and len(finding.evidence_ids) < MAX_WITH_AUTO:
            # Exactly one item states this number: cite it and mark it as added by Python.
            if matches[0] not in finding.evidence_ids:
                finding.evidence_ids.append(matches[0])
            finding.auto_cited_ids.append(matches[0])
            continue
        shown = number + ('%' if pct else '')
        hints.append(f'{shown} (matches {", ".join(matches[:4])})' if matches else f'{shown} (in no evidence item)')
    if hints:
        problems.append(('UNCITED_NUMBER', 'Numbers not stated by a cited evidence item: ' + ', '.join(hints)))
    return problems


def permitted_evaluations(catalog):
    """Assessment categories the retrieved records allow.

    SUPPORTED needs a relevant item (an abstract sentence naming the reaction in an article about the drug, or a
    drug-arm trial row naming it); NOT_EVALUABLE needs a retrieved record. NOT_FOUND is always allowed.
    """
    external = [i for i in catalog if i['id'][0] in 'PC']
    return [c for c, ok in (('SUPPORTED', any(i.get('evidential') for i in external)),
                            ('NOT_EVALUABLE', any(i.get('record') for i in external)),
                            ('NOT_FOUND', True)) if ok]


def restrict_categories(json_schema, evaluations=None, cite_ids=None):
    """Narrow a response schema so constrained decoding can only pick permitted categories and citable IDs.

    cite_ids: for Agent 2, the P and C items. Its evidence is external; the E items it sees are the FAERS
    claims under assessment, never evidence for them (numbers it restates from them are auto-cited).
    """
    defs = json_schema.get('$defs') or {}
    prop = ((defs.get('Evaluation') or {}).get('properties') or {}).get('category')  # every assessment
    if prop is not None and evaluations:
        prop['enum'] = [c for c in prop.get('enum', evaluations) if c in evaluations]
    ids = ((defs.get('Finding') or {}).get('properties') or {}).get('evidence_ids')
    if ids is not None and cite_ids:
        ids['items'] = {'type': 'string', 'enum': list(cite_ids)}
    return json_schema


def tool_scope_problems(name, finding, by_id):
    """Agent 1: each tool component must rest on its own tool's output (statistics may be cited in addition)."""
    if name not in TOOL_SOURCES:
        return []
    keys = TOOL_SOURCES[name]
    own = [i for i in finding.evidence_ids if i in by_id and any(
        p.startswith(f'/current/evidence_profile/{k}') or p.startswith(f'/derived/{k}') for p in by_id[i]['paths'] for k in keys)]
    options = [i['id'] for i in by_id.values() if any(p.startswith(f'/current/evidence_profile/{k}') for p in i['paths'] for k in keys)]
    if own or not options:  # no items for this tool at all: nothing of its own to cite
        return []
    return [('OUT_OF_SCOPE_EVIDENCE', f'The {TOOL_LABELS[name]} component must cite that tool\'s evidence'
             + (f' ({", ".join(options[:6])})' if options else ''))]


NAMED = {'drug_class': re.compile(r'^Classmate (.+?):'), 'comedication': re.compile(r'^Co-drug (.+?):')}


def specificity_problems(name, finding, by_id):
    """Agent 1 names the drugs the tool reports instead of "class-level support" or "co-medications"."""
    pattern = NAMED.get(name)
    if pattern is None:
        return []
    names = [m.group(1) for i in by_id.values() if (m := pattern.match(i['statement']))]
    if not names or any(re.search(r'\b' + re.escape(n) + r'\b', finding.text, re.I) for n in names):
        return []
    what = 'classmate' if name == 'drug_class' else 'co-medication'
    return [('NOT_SPECIFIC', f'Name the {what}s the tool reports, with their values (for example {", ".join(names[:3])})')]


def evaluation_problems(name, evaluation, by_id, facts=None):
    """Agent 2: each category needs the external evidence its definition requires."""
    ids = [i for i in evaluation.rationale.evidence_ids if i in by_id]
    category = evaluation.category
    records = [i for i in by_id.values() if i['id'][0] in 'PC' and i.get('record')]
    if not records and category != 'NOT_FOUND':
        return [('NOT_FOUND_REQUIRED', 'No publications or trials were retrieved: use NOT_FOUND')]
    if name in ((facts or {}).get('unvalidated_findings') or ()) and category not in ('NOT_EVALUABLE', 'NOT_FOUND'):
        return [('NOT_EVALUABLE_REQUIRED', f'The {TOOL_LABELS[name]} claim did not pass validation, so it cannot be '
                 'assessed: use NOT_EVALUABLE')]
    if category == 'NOT_FOUND':
        return []
    if category == 'NOT_EVALUABLE':
        if any(by_id[i].get('record') and i[0] in 'PC' for i in ids):
            return []
        return [('EXTERNAL_EVIDENCE_NOT_CITED', 'NOT_EVALUABLE must cite the retrieved publication or trial records it '
                 'found unsuitable; with no relevant records, use NOT_FOUND')]
    cited = [by_id[i] for i in ids if i[0] in 'PC']
    relevant = [i for i in cited if i.get('evidential')]
    if not relevant:
        options = [i['id'] for i in records if i.get('evidential')][:6]
        return [('EXTERNAL_EVIDENCE_NOT_CITED', 'SUPPORTED must cite an abstract sentence naming the reaction, or a trial '
                 'row reporting it in drug arms' + (f' (available: {", ".join(options)})' if options else
                                                     '; none was retrieved, so use NOT_EVALUABLE or NOT_FOUND'))]
    if name in NAMED:
        # Component-specific support: the evidence must name a classmate or co-drug the tool reports.
        names = [m.group(1) for i in by_id.values() if (m := NAMED[name].match(i['statement']))]
        if names and not any(re.search(r'\b' + re.escape(n) + r'\b', i['statement'], re.I) for i in relevant for n in names):
            what = 'classmate' if name == 'drug_class' else 'co-drug'
            return [('NOT_COMPONENT_SPECIFIC', f'SUPPORTED for the {TOOL_LABELS[name]} component must cite evidence naming '
                     f'a {what} the tool reports ({", ".join(names[:4])}); evidence about the index drug alone, or the '
                     'reaction occurring during a combination regimen, does not support it: use NOT_EVALUABLE')]
    return []


SENTENCES = re.compile(r'(?<=[.;!?])\s+')
NEGATED = re.compile(r'\b(?:no|not|lacks?|lacking|absence|absent|without|none|neither|nor|cannot)\b', re.I)
HEDGE = re.compile(r'\b(?:may|might|could|possibl\w*|potential\w*|perhaps|unclear|uncertain\w*|whether|hypothes\w+|'
                   r'cannot (?:be )?(?:exclud\w*|rul\w+ out)|suggests?|consistent with)\b', re.I)
CAUSAL = re.compile(r'\b(?:caused by|causes?|causing|due to|attributable to|attributed to|result(?:s|ed|ing)? from|driven by|'
                    r'explained by|because of|induced by|is the cause|likely (?:due|driven|influenced|explained|caused|reflects?))\b', re.I)
# Claims of proof; negated forms ("does not establish causality") are the correct caveat.
# What further studies would need to do is not a claim of proof ("to confirm causality, trials are needed").
REQUIREMENT = re.compile(r'\b(?:to|would|needed|required|necessary|needs?|requires?)\b', re.I)
CERTAINTY = re.compile(r'\b(?:proves?|proven|establish\w* (?:a )?causal\w*|confirms? (?:a )?causal\w*)\b', re.I)
# Reporting artifacts offered as the explanation of the data ("the rise reflects stimulated reporting").
# Describing FAERS reporting trends or patterns, which is what Tool 1 measures, is not an artifact claim.
ARTIFACT = re.compile(r'\b(?:reporting (?:dynamics|artifacts?)|notoriety|stimulated reporting|publicity|'
                      r'media attention|weber effect|reporting bias)\b', re.I)
EXPLAINS = re.compile(r'\b(?:reflect\w*|explain\w*|driven|due to|result\w* (?:of|from)|caused|artifact of|attribut\w*|because)\b', re.I)
TREND_CLAIMS = (('INCREASING', re.compile(r'\b(?:increasing|rising|upward|growing) (?:\w+ )?trend|trend (?:is|was|has been) (?:increasing|rising)', re.I)),
                ('DECREASING', re.compile(r'\b(?:decreasing|declining|downward|falling) (?:\w+ )?trend|trend (?:is|was|has been) (?:decreasing|declining)', re.I)),
                ('STABLE', re.compile(r'\bstable (?:\w+ )?trend|trend (?:is|was|remains|has been) stable', re.I)))
NO_CLASS_SUPPORT = re.compile(r'\b(?:no|lacks?|lacking|without|absence of|not supported by)\s+(?:any\s+)?(?:\w+\s+){0,2}'
                              r'(?:classmates?|class(?:-level)?|drug class)\b', re.I)
CLASS_SUPPORT = re.compile(r'\b(?:classmates?|class(?:-level)? (?:evidence|data)|drug class)\b(?:\s+\w+){0,5}\s+'
                           r'(?:support|supports|supporting|share|shares|corroborate|corroborates)\b', re.I)
NOT_LABELLED = re.compile(r'\b(?:not|never) (?:\w+ ){0,2}(?:listed|documented|described|mentioned|included|labell?ed)'
                          r'(?: \w+){0,3} (?:in|on|by) the (?:\w+ )?label|\bunlabell?ed\b|absent from the (?:\w+ )?label|'
                          r'label does not (?:list|mention|describe|document|include)', re.I)
LABELLED = re.compile(r'\b(?:listed|documented|described|included|labell?ed|warned) (?:\w+ ){0,2}(?:in|on|by) the (?:\w+ )?label|'
                      r'\blabel (?:documents|lists|describes|includes|warns|mentions)\b', re.I)
def _unquoted(text):
    return re.sub(r'"[^"]*"|“[^”]*”', ' ', text)


# The correct caveat ("causality cannot be established due to confounding") is not a causal claim.
CAUSALITY_CAVEAT = re.compile(r'\b(?:causal\w*|causes?)\b[^.;]{0,40}\b(?:cannot|can ?not|could not|is not|are not|not be|remains? '
                              r'(?:unclear|unknown|uncertain|unestablished))\b|\b(?:cannot|can ?not|could not|does not|do not|did not|'
                              r'not)\s+(?:be\s+)?(?:establish|determin|confirm|prove|infer|attribut)\w*', re.I)


# "due to" that explains the state of the evidence, not the reaction: "inconclusive due to sparse data",
# "the rate ratio is not available due to...", "not individually assessed due to retrieval scope".
EVIDENCE_STATUS = re.compile(r'\b(?:inconclusive|not[ _]evaluable|not (?:\w+ )?(?:available|assessed|evaluated|estimable|computed|calculated|'
                             r'identified|retrieved)|unavailable|missing|limited|excluded|insufficient|sparse|uncertain\w*|'
                             r'interpret\w*|classif\w*|categori[sz]\w*)\b', re.I)
EVIDENCE_REASON = re.compile(r'^\W*(?:the\s+|a\s+|very\s+)*(?:sparse|low (?:case |report )?(?:counts?|numbers?)|small (?:samples?|numbers?)|'
                             r'few (?:cases|reports)|limited (?:data|retrieval|search|evidence|scope)|missing (?:data|evidence)|'
                             r'insufficient|(?:lack|absence) of\b|retrieval|search)', re.I)


def _evidence_reason(sentence, match):
    """True when the causal phrase explains a limitation of the evidence rather than the reaction."""
    return bool(EVIDENCE_STATUS.search(sentence[:match.start()]) or EVIDENCE_REASON.search(sentence[match.end():]))


def _quote(sentence):
    sentence = sentence.strip()
    return f' in: "{sentence[:200]}{"..." if len(sentence) > 200 else ""}"'


def explanation_problems(text, field):
    """Causes stated as fact, and unqualified reporting-artifact speculation outside the sections meant for it.

    Qualified statements pass anywhere ("may reflect reporting bias", "confounding cannot be excluded").
    """
    problems = []
    for sentence in SENTENCES.split(_unquoted(text)):
        hedged = bool(HEDGE.search(sentence))
        causal = CAUSAL.search(sentence)
        if causal and not hedged and not CAUSALITY_CAVEAT.search(sentence) and not _evidence_reason(sentence, causal):
            problems.append(('UNSUPPORTED_EXPLANATION', f'States a cause as fact ("{CAUSAL.search(sentence).group(0)}")'
                             + _quote(sentence) + '; FAERS cannot establish causes: qualify it ("may", "could") or remove it'))
        if CERTAINTY.search(sentence) and not NEGATED.search(sentence) and not hedged and not REQUIREMENT.search(sentence):
            problems.append(('UNSUPPORTED_EXPLANATION', f'Claims proof ("{CERTAINTY.search(sentence).group(0)}")'
                             + _quote(sentence) + '; these data cannot establish causality'))
        if ARTIFACT.search(sentence) and EXPLAINS.search(sentence) and not hedged:
            problems.append(('UNSUPPORTED_EXPLANATION', f'Asserts "{ARTIFACT.search(sentence).group(0)}" as fact'
                             + _quote(sentence) + '; no evidence item shows it: qualify it ("may reflect") or remove it'))
    return problems


def consistency_problems(text, facts, field):
    """Statements that contradict the deterministic tool outputs or the analyst's pattern."""
    if not facts:
        return []
    problems = []
    others = [d.upper() for d in facts.get('other_drugs') or []]
    for sentence in SENTENCES.split(_unquoted(text)):
        about_other = any(re.search(r'\b' + re.escape(d) + r'\b', sentence.upper()) for d in others)
        negated = bool(NEGATED.search(sentence))
        trend = facts.get('trend')
        if trend in ('INCREASING', 'DECREASING', 'STABLE') and not about_other and not negated:
            for claimed, pattern in TREND_CLAIMS:
                if claimed != trend and pattern.search(sentence):
                    problems.append(('CONTRADICTS_EVIDENCE', f'Says the trend is {claimed.lower()}; Tool 1 reports {trend}'))
        n_sup = facts.get('n_supporting')
        if n_sup and NO_CLASS_SUPPORT.search(sentence):
            problems.append(('CONTRADICTS_EVIDENCE', f'Says there is no class support; Tool 2 found {n_sup} supporting classmate(s)'))
        if n_sup == 0 and facts.get('n_evaluable') and CLASS_SUPPORT.search(sentence) and not negated:
            problems.append(('CONTRADICTS_EVIDENCE', 'Says classmates support the signal; Tool 2 found none of the evaluable classmates supporting'))
        label = facts.get('label_status')
        if not about_other and label in ('EXACT', 'MEDDRA_LLT') and NOT_LABELLED.search(sentence):
            problems.append(('CONTRADICTS_EVIDENCE', f'Says the label does not document the reaction; Tool 6 found a {label} match'))
        if not about_other and not negated and label == 'NOT_IDENTIFIED' and facts.get('broader_status') == 'NONE_FOUND' \
                and LABELLED.search(sentence):
            problems.append(('CONTRADICTS_EVIDENCE', 'Says the label documents the reaction; Tool 6 found neither the reaction nor its broader concept'))
    return list(dict.fromkeys(problems))


def validate_findings(data, catalog, schema=SignalAnalysis, facts=None):
    """Check every finding on its own; set invalid ones aside instead of rejecting the answer.

    Every field of the three schemas is one Finding (Agents 1 and 3) or one Evaluation (Agent 2).
    catalog: the evidence items this agent was shown. Returns submitted (the whole answer, with
    auto-cited IDs added), accepted (invalid fields set to None), rejected items with error codes,
    required-field failures, per-field status and a report describing the whole submitted answer.
    Only a schema mismatch raises.
    """
    report = {key: None for key in REPORT_KEYS}
    truncated = trim_citations(data)
    try:
        parsed = schema.model_validate(data)
    except ValidationError as exc:
        report['schema_valid'] = False
        raise EvidenceValidationError(str(exc), report) from exc
    report.update({key: True for key in REPORT_KEYS})
    by_id = {item['id']: item for item in catalog}
    facts = dict(facts or {})
    rejected, required_failures, sections, drop = [], [], {}, set()
    for name in type(parsed).model_fields:
        value = getattr(parsed, name)
        finding = value.rationale if isinstance(value, Evaluation) else value
        finding.auto_cited_ids.clear()  # never trust a model-supplied value
        problems = (check_finding(finding, by_id, restated=('E',) if schema is ExternalAnalysis else ())
                    + consistency_problems(finding.text, facts, name)
                    + explanation_problems(finding.text, name))
        if isinstance(value, Evaluation):
            problems += evaluation_problems(name, value, by_id, facts)
        elif schema is SignalAnalysis:
            problems += tool_scope_problems(name, finding, by_id) + specificity_problems(name, finding, by_id)
        sections[name] = 'FAILED' if problems else 'VALIDATED'
        if not problems:
            continue
        rejected.append({'finding_path': f'/{name}', 'error_code': problems[0][0],
                         'error_codes': list(dict.fromkeys(c for c, _ in problems)),
                         'error_detail': '; '.join(dict.fromkeys(d for _, d in problems)), 'finding': value.model_dump()})
        drop.add(name)
        for code, _ in problems:
            report[CODE_FLAGS[code]] = False
        if name in REQUIRED_FIELDS:
            required_failures.append({'field': name, 'error_code': 'REQUIRED_FINDING_INVALID',
                                      'error_detail': f'{name} has no valid finding'})
    submitted = parsed.model_dump()
    accepted = {k: (None if k in drop else v) for k, v in submitted.items()}
    total = len(submitted)
    return {'submitted': submitted, 'accepted': accepted, 'rejected': rejected,
            'required_failures': required_failures, 'section_status': sections, 'report': report,
            'counts': {'total_findings': total, 'valid_findings': total - len(drop), 'rejected_findings': len(drop),
                       'auto_cited_ids': sum(len(f.get('auto_cited_ids', [])) for f in _findings(submitted)),
                       'truncated_citations': truncated}}


def _findings(value):
    if isinstance(value, dict):
        if 'evidence_ids' in value:
            yield value
        for child in value.values():
            yield from _findings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _findings(child)


def expand(accepted, catalog):
    """Copy of an accepted answer where each finding also lists its evidence items in full."""
    by_id = {item['id']: item for item in catalog}
    def walk(value):
        if isinstance(value, dict):
            out = {k: walk(v) for k, v in value.items()}
            if 'evidence_ids' in value:
                out['evidence'] = [by_id[i] for i in value['evidence_ids'] if i in by_id]
            return out
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value
    return walk(accepted)


def trim_citations(data, limit=8):
    """Cut model citation lists to the schema's limit in place; returns how many IDs were dropped.

    Over-citation is trimmed, not fatal: whatever relied on a dropped ID fails the evidence checks.
    """
    if isinstance(data, list):
        return sum(trim_citations(v, limit) for v in data)
    if not isinstance(data, dict):
        return 0
    dropped = 0
    ids = data.get('evidence_ids')
    if isinstance(ids, list) and len(ids) > limit:
        dropped, data['evidence_ids'] = len(ids) - limit, ids[:limit]
    return dropped + sum(trim_citations(v, limit) for k, v in data.items() if k != 'evidence_ids')


def merge_repair(outcome, repair, schema):
    """Apply a targeted repair: only rejected fields may change, each with a valid value for its type.

    Anything else is skipped, so one malformed item cannot discard the rest of the repair.
    Returns the merged answer and the skipped items.
    """
    merged = dict(outcome['submitted'])
    allowed = {r['finding_path'] for r in outcome['rejected']}
    skipped = []
    for item in repair.get('findings') or []:
        path = item.get('finding_path') if isinstance(item, dict) else None
        if path not in allowed or item.get('finding') is None:
            continue  # unknown path, an accepted finding, or withdrawn: keep the original
        field = path[1:]
        model = schema.model_fields[field].annotation
        try:
            merged[field] = model.model_validate(item['finding']).model_dump()
        except ValidationError as exc:
            skipped.append({'finding_path': path, 'reason': str(exc).splitlines()[0]})
    return merged, skipped


def validate(data, catalog, schema=SignalAnalysis, facts=None):
    """Strict check: any rejected item fails the whole answer (used where all must hold)."""
    outcome = validate_findings(data, catalog, schema, facts)
    if outcome['rejected'] or outcome['required_failures']:
        details = [r['error_detail'] for r in outcome['rejected']] + [r['error_detail'] for r in outcome['required_failures']]
        raise EvidenceValidationError('; '.join(dict.fromkeys(details)), outcome['report'])
    return outcome['submitted']
