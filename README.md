<div align="center">

# FAERS Agentic Investigation

**Scalable Deterministic and Agentic Investigation of FAERS Pharmacovigilance Safety Signals in Hematologic Cancers**

[![arXiv](https://img.shields.io/badge/arXiv-2612.41316-b31b1b)](https://arxiv.org/abs/2612.41316)
[![IEEE BigData 2026](https://img.shields.io/badge/IEEE%20BigData-2026-00629b)](https://arxiv.org/abs/2612.41316)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)
![DuckDB](https://img.shields.io/badge/DuckDB-Parquet-fff000)
![LangGraph](https://img.shields.io/badge/LangGraph-two%20agents-1c3c3c)
![LiteLLM](https://img.shields.io/badge/LiteLLM-OpenAI%20%7C%20Ollama-6e56cf)

[Overview](#overview) | [Features](#features) | [Results](#results) | [Installation](#installation) |
[Quick start](#quick-start) | [Reproducing the paper](#reproducing-the-paper) | [Citation](#citation)

</div>

## Overview

Disproportionality screening of the FDA Adverse Event Reporting System (FAERS) flags thousands of drug-event
pairs, far more than experts can review by hand. This framework takes each flagged pair from a statistical
signal to a structured, source-cited investigation, for blood cancer cohorts.

It separates what can be **computed** from what has to be **interpreted**: statistics and evidence profiles
are deterministic SQL and Python, while LLM agents only explain that evidence and look for external support.
Their output is then checked by code.

```mermaid
flowchart LR
    A[openFDA adverse<br>event reports] --> B[Parquet + DuckDB<br>deduplication]
    B --> C[Stage 1<br>ROR, PRR, EBGM]
    C --> D[Stage 2<br>six evidence tools]
    D --> E[Stage 3<br>signal analyst]
    E --> F[external evidence<br>researcher]
    G[(PubMed<br>ClinicalTrials.gov)] --> F
    F --> H{deterministic<br>validation}
    H -- rejected: one revision --> F
    H --> I[report tables<br>and expert review]
```

## Features

**Signal detection and evidence profiling**
- About 20.7 million FAERS reports queried with DuckDB over Parquet, on CPU.
- Identifier-based report deduplication and MedDRA-based filtering of non-adverse-event terms.
- ROR, PRR and EBGM/EBGM05 (Gamma-Poisson Shrinker) screening per cancer cohort.
- Six deterministic tools per signal: temporal pattern, drug class, disease context, co-medications,
  severity and FDA labeling.

**Agentic investigation**
- Two LangGraph agents: one integrates the FAERS evidence, one assesses it against PubMed and
  ClinicalTrials.gov.
- Every finding cites evidence identifiers; numbers, identifiers and citations are validated in Python.
- Rejected findings get one targeted revision. Findings that still fail are reported, not hidden.
- Any LiteLLM model: hosted (GPT-6-Luna in the paper) or local through Ollama (Qwen3.5).

**Running at scale**
- Parallel workers, resumable checkpoints and caching of external API responses.
- Expert approvals and corrections stored in a DuckDB research memory.
- CSV, JSON and HTML reports.

## Results

| Cohort | Stage 1 signals | Investigated (after SOC filtering) |
| --- | --- | --- |
| Multiple myeloma | 3,458 | 2,428 |
| Acute myeloid leukemia | 1,474 | 1,041 |
| B-cell non-Hodgkin lymphoma | 2,452 | 1,754 |

As reported in the [paper](https://arxiv.org/abs/2612.41316):

- **5,220 of 5,223** candidate signals (99.9%) completed investigation and passed automated validation.
- External evidence supported **41.3–43.5%** of core drug-event associations.
- **42.4–46.2%** of signals had at least one supported contextual component.
- External support was negligibly correlated with disproportionality strength.

## Repository layout

| Path | Contents |
| --- | --- |
| `data_pipeline/` | openFDA download, Parquet conversion and DuckDB warehouse |
| `signal_agent/stage0_preprocessing/` | Report deduplication and reaction filtering |
| `signal_agent/stage1_signal_detection/` | Disproportionality statistics and EBGM |
| `signal_agent/stage2_agent/` | The six deterministic evidence tools |
| `signal_agent/stage3_agent/` | Two-agent workflow, external retrieval, validation and reports |
| `signal_agent/analysis/` | Scripts for the analyses in the paper |
| `signal_agent/tests/` | Unit tests |

Full method settings are in [signal_agent/README.md](signal_agent/README.md).

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/hosseinsholehrasa/FAERS-Agentic-Investigation.git
cd FAERS-Agentic-Investigation
python3 -m venv .venv
source .venv/bin/activate
pip install -r signal_agent/requirements.txt
pip install pandas requests      # only for the data pipeline
cp .env.example .env
```

For Stage 3, set these in `.env`:

| Variable | Needed for |
| --- | --- |
| `OPENAI_API_KEY` | Hosted OpenAI models. Not needed with Ollama. |
| `NCBI_API_KEY`, `NCBI_EMAIL` | PubMed retrieval (a key raises the rate limit). |

## Quick start

**1. Build the data.** MedDRA is licensed and not included: obtain version 29.0 (MedAscii) from the MedDRA
MSSO and put it in `data/parquet/MedDRA_29_0_English/`.

```bash
python3 data_pipeline/00_humandrug_downloader.py
python3 data_pipeline/01_build_raw.py
python3 data_pipeline/02_build_reference_core.py
python3 data_pipeline/03_build_event_core.py
```

**2. Detect and profile signals** (Stages 1 and 2). The myeloma run used about 65 GiB of RAM with 32 workers.

```bash
python3 -m signal_agent.run_pipeline --cohort MYELOMA --workers 32    # or LEUKEMIA, LYMPHOMA
```

**3. Investigate** (Stage 3). Stage 2 writes an `audit_trail_*.json` file to
`signal_agent/output/deterministic/`; pass it as `--audit`. Add `--limit 5` for a first trial run.

```bash
# Hosted model
python3 -m signal_agent.stage3_agent --audit AUDIT.json --output RESULTS.json \
    --model openai/gpt-6-luna --external-evidence --workers 16

# Local model (needs a running Ollama server)
python3 -m signal_agent.stage3_agent --audit AUDIT.json --output RESULTS.json \
    --model ollama_chat/qwen3.5:9b --external-evidence
```

**4. Build the report tables.**

```bash
python3 -m signal_agent.stage3_agent.report REPORT_DIR MODEL_NAME=RESULTS.json
```

## Reproducing the paper

The analysis commands for the funnel, reaction filtering, run time, model comparison (Cohen's kappa) and
added-value tables are listed in [signal_agent/README.md](signal_agent/README.md#paper-analyses).

openFDA changes over time, so a new download will not give the paper's exact counts, and LLM output can differ
between runs.

## Tests

```bash
python3 -m unittest discover -s signal_agent/tests -t .
```

## Responsible use

FAERS reports are spontaneous and unverified. Disproportionality and external support are
**hypothesis-generating**: they do not establish causality or incidence, and nothing here is medical advice.
Automated validation checks consistency with the cited evidence, not clinical truth.

## License

The code is released under the [MIT License](LICENSE). The license does not cover MedDRA or the source data.

## Citation

The paper is accepted at the 2026 IEEE International Conference on Big Data (IEEE BigData 2026).

```bibtex
@misc{sholehrasa2026faers,
  title         = {Scalable Deterministic and Agentic Investigation of {FAERS} Pharmacovigilance Safety
                   Signals in Hematologic Cancers},
  author        = {Sholehrasa, Hossein and Xu, Xuan and Raza, Shahzad and Caragea, Doina and
                   Shaukat, Muhammad Talha and Anwer, Faiz and Jaberi-Douraki, Majid},
  year          = {2026},
  eprint        = {2612.41316},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.QM},
  url           = {https://arxiv.org/abs/2612.41316}
}
```
