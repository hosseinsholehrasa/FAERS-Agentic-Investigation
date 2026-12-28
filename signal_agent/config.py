#!/usr/bin/env python3
"""Fixed configuration: cohort definitions, drug lists and thresholds.

These were set before results were inspected. The same code runs on every cohort; select
one with --cohort.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "duckdb" / "openfda.duckdb"

SIGNAL_AGENT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = SIGNAL_AGENT_ROOT / "output"


@dataclass(frozen=True)
class Drug:
    canonical: str                  # canonical identity used everywhere downstream
    name_patterns: tuple[str, ...]  # LIKE patterns against UPPER(medicinalproduct)
    drug_class: str
    is_target: bool = True          # False = background co-medication (steroids, bone-supportive agents): tracked
                                    # for the comedication tool, never screened in Stage 1.


@dataclass(frozen=True)
class Cohort:
    name: str
    indication_patterns: tuple[str, ...]   # LIKE patterns against UPPER(drugindication)
    drugs: tuple[Drug, ...]                # target drugs only (is_target=True)
    background_drugs: tuple[Drug, ...] = ()  # non-target co-medications (is_target=False)
    disease_status_map: dict[str, str] = field(default_factory=dict)
    # exact UPPER(TRIM(drugindication)) value -> disease-status label; anything
    # in indication_patterns but not in this map is DISEASE_STATUS_UNSPECIFIED

    def all_drugs(self) -> tuple[Drug, ...]:
        return self.drugs + self.background_drugs

    def drug_by_name(self, canonical: str) -> Drug:
        for drug in self.all_drugs():
            if drug.canonical == canonical:
                return drug
        raise KeyError(f"Unknown canonical drug name in cohort {self.name}: {canonical}")

    def classmates(self, canonical: str) -> tuple[Drug, ...]:
        """Other target drugs with the same drug class. Background co-medications are never
        classmates: the question is whether related therapies show the same event.
        """
        target = self.drug_by_name(canonical)
        return tuple(
            d for d in self.drugs
            if d.drug_class == target.drug_class and d.canonical != canonical
        )

    def disease_status(self, indication: str) -> str:
        return self.disease_status_map.get(
            (indication or "").strip().upper(), "UNSPECIFIED"
        )


# ============================================================
# Multiple myeloma
# ============================================================
# Drug-name patterns are matched against core.event_drugs.medicinalproduct.

MYELOMA_INDICATION_TERMS: tuple[str, ...] = (
    "PLASMA CELL MYELOMA",
    "MULTIPLE MYELOMA",
    "PLASMA CELL MYELOMA IN REMISSION",
    "PLASMA CELL MYELOMA REFRACTORY",
    "PLASMA CELL MYELOMA RECURRENT",
    "MYELOMA RECURRENCE",
    "MULTIPLE MYELOMA WITHOUT MENTION OF REMISSION",
    "MYELOMA",
    "MYELOMA CAST NEPHROPATHY",
    "LEPTOMENINGEAL MYELOMATOSIS",
    "IGG MYELOMA",
    "MULTIPLE MYELOMA PROGRESSION",
    "MYELOMATOSIS",
)
# MYELOMALACIA (a spinal cord condition) is excluded. These are exact-match
# values for UPPER(TRIM(drugindication)), not substring patterns.

MYELOMA_DISEASE_STATUS_MAP: dict[str, str] = {
    "PLASMA CELL MYELOMA IN REMISSION": "REMISSION",
    "PLASMA CELL MYELOMA REFRACTORY": "REFRACTORY",
    "PLASMA CELL MYELOMA RECURRENT": "RECURRENT",
    "MYELOMA RECURRENCE": "RECURRENT",
    "MULTIPLE MYELOMA PROGRESSION": "PROGRESSION",
    "MULTIPLE MYELOMA WITHOUT MENTION OF REMISSION": "ACTIVE_UNSPECIFIED",
}

MYELOMA_DRUGS: tuple[Drug, ...] = (
    # IMiDs
    Drug("LENALIDOMIDE", ("%LENALIDOMIDE%", "%REVLIMID%"), "IMID"),
    Drug("POMALIDOMIDE", ("%POMALIDOMIDE%", "%POMALYST%"), "IMID"),
    Drug("THALIDOMIDE", ("%THALIDOMIDE%", "%THALOMID%"), "IMID"),
    # Proteasome inhibitors
    Drug("BORTEZOMIB", ("%BORTEZOMIB%", "%VELCADE%"), "PROTEASOME_INHIBITOR"),
    Drug("CARFILZOMIB", ("%CARFILZOMIB%", "%KYPROLIS%"), "PROTEASOME_INHIBITOR"),
    Drug("IXAZOMIB", ("%IXAZOMIB%", "%NINLARO%"), "PROTEASOME_INHIBITOR"),
    # Anti-CD38 monoclonal antibodies
    Drug("DARATUMUMAB", ("%DARATUMUMAB%", "%DARZALEX%"), "ANTI_CD38_MAB"),
    Drug("ISATUXIMAB", ("%ISATUXIMAB%", "%SARCLISA%"), "ANTI_CD38_MAB"),
    # Anti-SLAMF7
    Drug("ELOTUZUMAB", ("%ELOTUZUMAB%", "%EMPLICITI%"), "ANTI_SLAMF7_MAB"),
    # XPO1 inhibitor
    Drug("SELINEXOR", ("%SELINEXOR%", "%XPOVIO%"), "XPO1_INHIBITOR"),
    # BCMA-directed therapies
    Drug("TECLISTAMAB", ("%TECLISTAMAB%", "%TECVAYLI%"), "BCMA_BISPECIFIC"),
    Drug("ELRANATAMAB", ("%ELRANATAMAB%", "%ELREXFIO%"), "BCMA_BISPECIFIC"),
    Drug("IDECABTAGENE VICLEUCEL", ("%IDECABTAGENE%", "%ABECMA%"), "BCMA_CAR_T"),
    Drug("CILTACABTAGENE AUTOLEUCEL", ("%CILTACABTAGENE%", "%CARVYKTI%"), "BCMA_CAR_T"),
    # GPRC5D-directed
    Drug("TALQUETAMAB", ("%TALQUETAMAB%", "%TALVEY%"), "GPRC5D_BISPECIFIC"),
    # Alkylators (older regimens)
    Drug("MELPHALAN", ("%MELPHALAN%", "%ALKERAN%"), "ALKYLATOR"),
    Drug("CYCLOPHOSPHAMIDE", ("%CYCLOPHOSPHAMIDE%",), "ALKYLATOR"),
)

# Background co-medications: tracked for the comedication tool
# in Stage 1, because they are near-universal in myeloma regimens.
MYELOMA_BACKGROUND_DRUGS: tuple[Drug, ...] = (
    Drug("DEXAMETHASONE", ("%DEXAMETHASONE%",), "STEROID", is_target=False),
    Drug("PREDNISONE", ("%PREDNISONE%",), "STEROID", is_target=False),
    Drug("PREDNISOLONE", ("%PREDNISOLONE%",), "STEROID", is_target=False),
    Drug("METHYLPREDNISOLONE", ("%METHYLPREDNISOLONE%",), "STEROID", is_target=False),
    Drug("ZOLEDRONIC ACID", ("%ZOLEDRONIC%", "%ZOMETA%"), "BONE_SUPPORTIVE", is_target=False),
    Drug("DENOSUMAB", ("%DENOSUMAB%", "%XGEVA%"), "BONE_SUPPORTIVE", is_target=False),
    Drug("PAMIDRONATE", ("%PAMIDRONATE%",), "BONE_SUPPORTIVE", is_target=False),
)

MYELOMA = Cohort(
    name="MYELOMA",
    indication_patterns=MYELOMA_INDICATION_TERMS,
    drugs=MYELOMA_DRUGS,
    background_drugs=MYELOMA_BACKGROUND_DRUGS,
    disease_status_map=MYELOMA_DISEASE_STATUS_MAP,
)


# ============================================================
# Acute myeloid leukemia
# ============================================================
# Indication terms are exact drugindication values. Terms that do not specify the
# lineage (for example "MYELOID LEUKAEMIA") are excluded.

LEUKEMIA_INDICATION_TERMS: tuple[str, ...] = (
    "ACUTE MYELOID LEUKAEMIA",
    "ACUTE MYELOID LEUKEMIA",
    "ACUTE MYELOID LEUKAEMIA RECURRENT",
    "ACUTE MYELOID LEUKAEMIA REFRACTORY",
    "ACUTE MYELOID LEUKAEMIA (IN REMISSION)",
    "ACUTE PROMYELOCYTIC LEUKAEMIA",
    "ACUTE MYELOMONOCYTIC LEUKAEMIA",
    "ACUTE MONOCYTIC LEUKAEMIA",
    "ACUTE MEGAKARYOCYTIC LEUKAEMIA",
)

LEUKEMIA_DISEASE_STATUS_MAP: dict[str, str] = {
    "ACUTE MYELOID LEUKAEMIA RECURRENT": "RECURRENT",
    "ACUTE MYELOID LEUKAEMIA REFRACTORY": "REFRACTORY",
    "ACUTE MYELOID LEUKAEMIA (IN REMISSION)": "REMISSION",
}

LEUKEMIA_DRUGS: tuple[Drug, ...] = (
    Drug("VENETOCLAX", ("%VENETOCLAX%", "%VENCLEXTA%"), "BCL2_INHIBITOR"),
    Drug("MIDOSTAURIN", ("%MIDOSTAURIN%", "%RYDAPT%"), "FLT3_INHIBITOR"),
    Drug("GILTERITINIB", ("%GILTERITINIB%", "%XOSPATA%"), "FLT3_INHIBITOR"),
    Drug("QUIZARTINIB", ("%QUIZARTINIB%", "%VANFLYTA%"), "FLT3_INHIBITOR"),
    Drug("IVOSIDENIB", ("%IVOSIDENIB%", "%TIBSOVO%"), "IDH_INHIBITOR"),
    Drug("ENASIDENIB", ("%ENASIDENIB%", "%IDHIFA%"), "IDH_INHIBITOR"),
    Drug("OLUTASIDENIB", ("%OLUTASIDENIB%", "%REZLIDHIA%"), "IDH_INHIBITOR"),
    Drug("GEMTUZUMAB OZOGAMICIN", ("%GEMTUZUMAB%", "%MYLOTARG%"), "CD33_ADC"),
    Drug("AZACITIDINE", ("%AZACITIDINE%", "%VIDAZA%"), "HYPOMETHYLATING_AGENT"),
    Drug("DECITABINE", ("%DECITABINE%", "%DACOGEN%"), "HYPOMETHYLATING_AGENT"),
)

# Background: AML induction chemotherapy (7+3), tracked for the comedication tool
LEUKEMIA_BACKGROUND_DRUGS: tuple[Drug, ...] = (
    Drug("CYTARABINE", ("%CYTARABINE%",), "INDUCTION_CHEMO", is_target=False),
    Drug("DAUNORUBICIN", ("%DAUNORUBICIN%",), "INDUCTION_CHEMO", is_target=False),
)

LEUKEMIA = Cohort(
    name="LEUKEMIA",
    indication_patterns=LEUKEMIA_INDICATION_TERMS,
    drugs=LEUKEMIA_DRUGS,
    background_drugs=LEUKEMIA_BACKGROUND_DRUGS,
    disease_status_map=LEUKEMIA_DISEASE_STATUS_MAP,
)


# ============================================================
# B-cell non-Hodgkin lymphoma
# ============================================================
# Indication terms are exact drugindication values, limited to B-cell NHL (DLBCL,
# follicular, mantle cell, marginal zone, Burkitt) to match the CD19/CD20/BTK
# drugs. T-cell, Hodgkin, CNS and AIDS-related lymphoma are excluded.

LYMPHOMA_INDICATION_TERMS: tuple[str, ...] = (
    "DIFFUSE LARGE B-CELL LYMPHOMA",
    "DIFFUSE LARGE B-CELL LYMPHOMA STAGE IV",
    "DIFFUSE LARGE B-CELL LYMPHOMA STAGE III",
    "DIFFUSE LARGE B-CELL LYMPHOMA STAGE II",
    "DIFFUSE LARGE B-CELL LYMPHOMA STAGE I",
    "DIFFUSE LARGE B-CELL LYMPHOMA REFRACTORY",
    "DIFFUSE LARGE B-CELL LYMPHOMA RECURRENT",
    "B-CELL LYMPHOMA",
    "B-CELL LYMPHOMA STAGE IV",
    "B-CELL LYMPHOMA REFRACTORY",
    "B-CELL LYMPHOMA RECURRENT",
    "FOLLICULAR LYMPHOMA",
    "FOLLICULAR LYMPHOMA STAGE IV",
    "FOLLICULAR LYMPHOMA STAGE III",
    "MANTLE CELL LYMPHOMA",
    "MANTLE CELL LYMPHOMA STAGE IV",
    "MANTLE CELL LYMPHOMA RECURRENT",
    "MANTLE CELL LYMPHOMA REFRACTORY",
    "MARGINAL ZONE LYMPHOMA",
    "SPLENIC MARGINAL ZONE LYMPHOMA",
    "EXTRANODAL MARGINAL ZONE B-CELL LYMPHOMA (MALT TYPE)",
    "PRIMARY MEDIASTINAL LARGE B-CELL LYMPHOMA",
    "HIGH-GRADE B-CELL LYMPHOMA",
    "BURKITT^S LYMPHOMA",
    "BURKITT'S LYMPHOMA",
    "NON-HODGKIN^S LYMPHOMA",
    "NON-HODGKIN'S LYMPHOMA",
    "DOUBLE HIT LYMPHOMA",
    "FOLLICULAR LYMPHOMA REFRACTORY",
    "FOLLICULAR LYMPHOMA RECURRENT",
)

LYMPHOMA_DISEASE_STATUS_MAP: dict[str, str] = {
    "DIFFUSE LARGE B-CELL LYMPHOMA REFRACTORY": "REFRACTORY",
    "DIFFUSE LARGE B-CELL LYMPHOMA RECURRENT": "RECURRENT",
    "B-CELL LYMPHOMA REFRACTORY": "REFRACTORY",
    "B-CELL LYMPHOMA RECURRENT": "RECURRENT",
    "MANTLE CELL LYMPHOMA RECURRENT": "RECURRENT",
    "MANTLE CELL LYMPHOMA REFRACTORY": "REFRACTORY",
    "FOLLICULAR LYMPHOMA REFRACTORY": "REFRACTORY",
    "FOLLICULAR LYMPHOMA RECURRENT": "RECURRENT",
}

LYMPHOMA_DRUGS: tuple[Drug, ...] = (
    Drug("RITUXIMAB", ("%RITUXIMAB%", "%RITUXAN%"), "ANTI_CD20_MAB"),
    Drug("OBINUTUZUMAB", ("%OBINUTUZUMAB%", "%GAZYVA%"), "ANTI_CD20_MAB"),
    Drug("POLATUZUMAB VEDOTIN", ("%POLATUZUMAB%", "%POLIVY%"), "CD79B_ADC"),
    Drug("TAFASITAMAB", ("%TAFASITAMAB%", "%MONJUVI%"), "ANTI_CD19_MAB"),
    Drug("LONCASTUXIMAB TESIRINE", ("%LONCASTUXIMAB%", "%ZYNLONTA%"), "CD19_ADC"),
    Drug("AXICABTAGENE CILOLEUCEL", ("%AXICABTAGENE%", "%YESCARTA%"), "CD19_CAR_T"),
    Drug("TISAGENLECLEUCEL", ("%TISAGENLECLEUCEL%", "%KYMRIAH%"), "CD19_CAR_T"),
    Drug("LISOCABTAGENE MARALEUCEL", ("%LISOCABTAGENE%", "%BREYANZI%"), "CD19_CAR_T"),
    Drug("MOSUNETUZUMAB", ("%MOSUNETUZUMAB%", "%LUNSUMIO%"), "CD20_BISPECIFIC"),
    Drug("EPCORITAMAB", ("%EPCORITAMAB%", "%EPKINLY%"), "CD20_BISPECIFIC"),
    Drug("GLOFITAMAB", ("%GLOFITAMAB%", "%COLUMVI%"), "CD20_BISPECIFIC"),
    Drug("IBRUTINIB", ("%IBRUTINIB%", "%IMBRUVICA%"), "BTK_INHIBITOR"),
    Drug("ACALABRUTINIB", ("%ACALABRUTINIB%", "%CALQUENCE%"), "BTK_INHIBITOR"),
    Drug("ZANUBRUTINIB", ("%ZANUBRUTINIB%", "%BRUKINSA%"), "BTK_INHIBITOR"),
)

# Background: R-CHOP-style chemotherapy, tracked for the comedication tool
LYMPHOMA_BACKGROUND_DRUGS: tuple[Drug, ...] = (
    Drug("CYCLOPHOSPHAMIDE", ("%CYCLOPHOSPHAMIDE%",), "CHEMO_BACKBONE", is_target=False),
    Drug("DOXORUBICIN", ("%DOXORUBICIN%",), "CHEMO_BACKBONE", is_target=False),
    Drug("VINCRISTINE", ("%VINCRISTINE%",), "CHEMO_BACKBONE", is_target=False),
    Drug("PREDNISONE", ("%PREDNISONE%",), "STEROID", is_target=False),
)

LYMPHOMA = Cohort(
    name="LYMPHOMA",
    indication_patterns=LYMPHOMA_INDICATION_TERMS,
    drugs=LYMPHOMA_DRUGS,
    background_drugs=LYMPHOMA_BACKGROUND_DRUGS,
    disease_status_map=LYMPHOMA_DISEASE_STATUS_MAP,
)


COHORTS: dict[str, Cohort] = {
    "MYELOMA": MYELOMA,
    "LEUKEMIA": LEUKEMIA,
    "LYMPHOMA": LYMPHOMA,
}

# Default cohort. Select another with --cohort.
ACTIVE_COHORT_NAME = "MYELOMA"


def get_cohort(name: str | None = None) -> Cohort:
    key = (name or ACTIVE_COHORT_NAME).upper()
    if key not in COHORTS:
        raise KeyError(f"Unknown cohort {key!r}; available: {sorted(COHORTS)}")
    return COHORTS[key]


def model_slug(model_id: str) -> str:
    """Filename fragment for a model or run ID, e.g. 'Qwen/Qwen3.5-9B' -> 'qwen3.5-9b'."""
    return model_id.split("/")[-1].lower().replace("_", "-")


# ============================================================
# Stage 1: disproportionality thresholds
#
# Fixed before results were inspected. Do not tune them on the results.
# ============================================================

MIN_CASE_COUNT = 3            # minimum co-occurring reports (a) to consider a pair
ROR_LOWER_CI_THRESHOLD = 1.0  # candidate requires ROR lower 95% CI > this
CI_Z = 1.96                   # z-score for a 95% CI on log(ROR) / log(PRR)

# EBGM (Gamma-Poisson Shrinker, DuMouchel 1999) shrinks unstable low-count
# estimates toward 1. EBGM05 > 2 is the screening threshold.
EBGM05_THRESHOLD = 2.0


# MedDRA System Organ Classes excluded from the candidate signals: procedural,
# administrative or out-of-scope categories, and Neoplasms (mostly the disease under
# study reported as a reaction).
EXCLUDED_SOCS: frozenset[str | None] = frozenset(
    {
        "Neoplasms benign, malignant and unspecified (incl cysts and polyps)",
        "Investigations",
        "Surgical and medical procedures",
        "Injury, poisoning and procedural complications",
        "Psychiatric disorders",
        "Product issues",
        "Social circumstances",
        None,  # unmapped/unspecified SOC
    }
)

SOC_FILTERED_SCOPE_SUFFIX = "_socfiltered"


# ============================================================
# Stage 2: agent stopping rule
# ============================================================

# Stage 2 runs all of AGENT_TOOL_NAMES on every signal. Outputs are filed under
# this run ID.
DETERMINISTIC_RUN_ID = "deterministic"

# De-duplication (stage0_preprocessing/faers_dedup.py): reports sharing an explicit
# case identifier count as one case in Stage 1 and Stage 2. Outputs of de-duplicated
# and raw runs have different names (dedup_suffix).
DEDUPLICATE_REPORTS = True


def dedup_suffix() -> str:
    """Filename tag for de-duplicated runs: Stage 1 candidates, cohort
    database and Stage 2 outputs."""
    return "_dedup" if DEDUPLICATE_REPORTS else ""


# The six Stage 2 tools, in execution order.
AGENT_TOOL_NAMES: tuple[str, ...] = (
    "temporal",
    "drug_class",
    "disease_context",
    "comedication",
    "severity",
    "known_safety",
)


# FDA label (core.label) sections searched by the known_safety tool.
AGENT_LABEL_COLUMNS: tuple[str, ...] = (
    "adverse_reactions",
    "boxed_warning",
    "warnings_and_cautions",
    "warnings",
    "contraindications",
    "drug_interactions",
)


# ClinicalTrials.gov condition searched with each drug (Stage 3 external evidence).
CTG_CONDITION_TERMS: dict[str, str] = {
    "MYELOMA": "multiple myeloma",
    "LEUKEMIA": "leukemia",
    "LYMPHOMA": "lymphoma",
}


# ============================================================
# Stage 3 LLM
# ============================================================
# Shared by both Stage 3 agents.
LLM_LITELLM_MODEL_ID = "ollama_chat/qwen3.5:9b"
LLM_MAX_NEW_TOKENS = 8192          # output tokens per call
LLM_TEMPERATURE = 0.0
LLM_REASONING_EFFORT = "none"      # for hosted reasoning models
LLM_SEED = 20261114               # fixed sampling seed for every hosted-model call (OpenAI: best-effort determinism)
LLM_TIMEOUT_SECONDS = 120          # per call; a timeout is a failed call, not a crashed investigation
# Per-signal limits for a Stage 3 investigation (three agents).
STAGE3_MAX_RETRIES_PER_AGENT = 1
STAGE3_MAX_CALLS_PER_SIGNAL = 6    # 3 initial calls + at most 1 retry per agent
STAGE3_MAX_TOKENS_PER_SIGNAL = 60000  # input + output over all calls
