# signal_agent

Stages 1-3 of the framework. FAERS disproportionality detects candidate signals, deterministic tools
characterise each one, and two LLM agents interpret the result and check it against external evidence.
Disproportionality and external support are hypothesis-generating, not causal evidence.

## Data

Run from the repository root. MedDRA 29.0 (MedAscii) goes in `data/parquet/MedDRA_29_0_English/`.

```bash
python3 data_pipeline/00_humandrug_downloader.py   # openFDA download, JSON to Zstandard Parquet
python3 data_pipeline/01_build_raw.py              # raw.* views
python3 data_pipeline/02_build_reference_core.py   # reference tables, including MedDRA
python3 data_pipeline/03_build_event_core.py       # reports, patients, drugs, reactions
```

Events are four normalised Parquet datasets sharing `report_id`, exposed as DuckDB views. Reference datasets
are DuckDB tables. openFDA changes over time, so a new download will not give the paper's exact counts.

## Cohorts and preprocessing

The paper uses `MYELOMA`, `LEUKEMIA` and `LYMPHOMA`.
`config.py` holds their indication vocabularies, target drugs, drug classes and thresholds.

- **Reaction filtering:** disease and disease-status terms, and administrative, procedural, diagnostic and
  monitoring terms, are removed. Excluded MedDRA SOCs are then applied to candidate signals.
- **Deduplication** (`stage0_preprocessing/faers_dedup.py`): reports sharing a `companynumb` or
  `reportduplicate` number are linked, if the identifier has at least 6 characters, is on at most 50 reports,
  and sex and age (within 1 year) agree across the group (at most 50 reports). The latest report by receipt date
  and version is kept. Matching uses explicit identifiers only, so duplicates without one remain.

## Stage 1: signal detection

For each target drug and reaction, a report is exposed when it lists the drug with a cohort indication; all
other FAERS reports are the comparator. ROR and PRR use a 0.5 continuity correction. EBGM and EBGM05 use the
Gamma-Poisson Shrinker, fitted per cohort over all drug-reaction pairs including zero counts. A pair is a
candidate when `a >= 3`, the lower 95% bound of ROR is above 1, and EBGM05 is above 2.

## Stage 2: six deterministic tools

| Tool | Question |
| --- | --- |
| `temporal` | Does the association persist across reporting years, and is it changing? |
| `drug_class` | Do other drugs in the same class show the same event? |
| `disease_context` | Is advanced disease documented more often in case reports? |
| `comedication` | Which co-medications are over-represented among cases? |
| `severity` | How serious are the cases, and who are the patients? |
| `known_safety` | Is the event already in the drug's FDA labeling? |

```bash
# Stages 1 and 2, one cohort (CPU only; the myeloma run used about 65 GiB of RAM with 32 workers)
python3 -m signal_agent.run_pipeline --cohort MYELOMA --workers 32
```

| Cohort | Stage 1 signals | After SOC filtering |
| --- | --- | --- |
| Myeloma | 3,458 | 2,428 |
| Leukemia | 1,474 | 1,041 |
| Lymphoma | 2,452 | 1,754 |

Results are written to `signal_agent/output/`. Existing candidate-signal files are reused unless
`--rebuild-stage1` is given.

## Stage 3: two-agent investigation

A LangGraph workflow runs the agents in sequence, one signal at a time:

1. **Integrated signal analysis:** combines the Stage 1 statistics and six tool profiles into structured
   findings that cite FAERS evidence (`E` identifiers).
2. **External evidence investigation:** assesses the core association and each of the six components against
   PubMed (`P`) and ClinicalTrials.gov (`C`) records, giving `SUPPORTED`, `NOT_EVALUABLE` or `NOT_FOUND`, a
   rationale, sources and evidence gaps.

Python checks schema, numbers, evidence identifiers and citations per finding. Rejected findings get one
revision; those still failing are reported as `NOT_VALIDATED`. Validation is not clinical confirmation.
LangGraph state is checkpointed in SQLite, investigations and reviews are stored in DuckDB, and API responses
are cached in SQLite.

```bash
pip install -r signal_agent/stage3_agent/requirements.txt
cp .env.example .env        # add your NCBI key; provider keys such as OPENAI_API_KEY go in the environment

# Hosted model (GPT-6-Luna in the paper)
python3 -m signal_agent.stage3_agent --audit AUDIT.json --output RESULTS.json \
    --model openai/gpt-6-luna --external-evidence --workers 16

# Local model through Ollama (Qwen3.5-9B or qwen3.5:4b)
python3 -m signal_agent.stage3_agent --audit AUDIT.json --output RESULTS.json \
    --model ollama_chat/qwen3.5:9b --external-evidence

# Report tables (claim_assessments.csv, signal_summary.csv, metrics, HTML)
python3 -m signal_agent.stage3_agent.report REPORT_DIR MODEL_NAME=RESULTS.json
```

`AUDIT.json` is the `audit_trail_*.json` written by Stage 2. Settings: temperature 0, reasoning disabled,
8,192 output tokens per call, at most 6 calls and 60,000 tokens per signal, 120 s per call, a maximum prompt
length of 90,000 characters, and five PubMed articles and five trials per signal with no publication-date cutoff. LLM output is not guaranteed to be identical between runs.

## Paper analyses

Run from the repository root.

| Result in the paper | Command (`python3 -m signal_agent.analysis.<name>`) |
| --- | --- |
| Cohort funnel: exposure reports and search space | `candidate_funnel` |
| MedDRA coverage and reaction filtering | `reaction_filtering` |
| Stage 1 and 2 run time and memory | `performance MYELOMA OUT_DIR --workers 32` |
| 100 signals for the model comparison | `select_comparison_signals AUDIT.json PILOT.selection.json OUT.json` |
| Cross-model agreement and kappa | `model_agreement REFERENCE.csv QWEN9B.csv QWEN4B.csv` |
| External support versus EBGM05 | `added_value MYELOMA=REPORT_DIR LEUKEMIA=REPORT_DIR LYMPHOMA=REPORT_DIR` |

The agreement inputs are each run's `claim_assessments.csv`. The reference may be a full-cohort report that
contains the 100 signals; agreement uses only claims validated by both models.

## Tests

```bash
python3 -m unittest discover -s signal_agent/tests -t .
```
