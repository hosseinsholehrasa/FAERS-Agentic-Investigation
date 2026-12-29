#!/usr/bin/env python3
"""Stage 0 reaction filtering.

Two targeted filters, instead of excluding whole MedDRA SOCs:

1. disease_progression_terms(cohort): reaction terms that are exactly the cohort's own
   indication or disease-status vocabulary (the indication leaking into the reaction field).
2. ADMINISTRATIVE_NOISE_TERMS: a short, reviewed list of administrative, procedural,
   diagnostic and monitoring terms.

build_event_soc_lookup() adds MedDRA SOC and HLT to each candidate signal.
"""

from __future__ import annotations

from .. import config

# Administrative and procedural reaction terms that are not adverse events. A short,
# reviewed list: excluding whole SOCs would also drop real safety signals.
ADMINISTRATIVE_NOISE_TERMS: frozenset[str] = frozenset(
    {
        "DEATH",
        "DISEASE PROGRESSION",
        "DRUG INEFFECTIVE",
        "DRUG INEFFECTIVE FOR UNAPPROVED INDICATION",
        "THERAPY NON-RESPONDER",
        "MEDICAL PROCEDURE",
        "NO ADVERSE EVENT",
        "OFF LABEL USE",
        "PRODUCT DOSE OMISSION ISSUE",
        "INAPPROPRIATE SCHEDULE OF DRUG ADMINISTRATION",
        # Procedures such as transplant and transfusion
        "ALLOGENIC STEM CELL TRANSPLANTATION",
        "CORD BLOOD TRANSPLANT THERAPY",
        "UNRELATED DONOR BONE MARROW TRANSPLANTATION THERAPY",
        "DONOR LEUKOCYTE INFUSION",
        "PLATELET TRANSFUSION",
        "RED BLOOD CELL TRANSFUSION",
        "ASPIRATION BONE MARROW",
        # Disease monitoring and response status
        "MINIMAL RESIDUAL DISEASE",
        # Cell-therapy procedure names
        "LYMPHOCYTE ADOPTIVE THERAPY",
        "AUTOLOGOUS HAEMATOPOIETIC STEM CELL TRANSPLANT",
        "APHERESIS",
        # Pregnancy-test results from the REMS monitoring required for thalidomide,
        # lenalidomide and pomalidomide
        "HUMAN CHORIONIC GONADOTROPIN INCREASED",
        "BLOOD HUMAN CHORIONIC GONADOTROPIN INCREASED",
        "HUMAN CHORIONIC GONADOTROPIN DECREASED",
        "HUMAN CHORIONIC GONADOTROPIN ABNORMAL",
        "HUMAN CHORIONIC GONADOTROPIN POSITIVE",
        "BLOOD HUMAN CHORIONIC GONADOTROPIN ABNORMAL",
        "BLOOD HUMAN CHORIONIC GONADOTROPIN DECREASED",
        "BLOOD HUMAN CHORIONIC GONADOTROPIN POSITIVE",
        "URINE HUMAN CHORIONIC GONADOTROPIN POSITIVE",
        "HUMAN CHORIONIC GONADOTROPIN NEGATIVE",
        "URINE HUMAN CHORIONIC GONADOTROPIN INCREASED",
        "URINE HUMAN CHORIONIC GONADOTROPIN ABNORMAL",
        "HUMAN CHORIONIC GONADOTROPIN",
        "BLOOD HUMAN CHORIONIC GONADOTROPIN NEGATIVE",
        "BLOOD HUMAN CHORIONIC GONADOTROPIN",
        "URINE HUMAN CHORIONIC GONADOTROPIN NEGATIVE",
        "URINE HUMAN CHORIONIC GONADOTROPIN DECREASED",
        # Relapse terms without a lineage
        "LEUKAEMIA RECURRENT",
    }
)

# ------------------------------------------------------------------
# Disease-monitoring and diagnostic-panel biomarkers
#
# A reaction term is monitoring noise if it is a routine part of diagnosing, staging or
# monitoring this cohort's disease. The lists are cohort-specific and reviewed by hand;
# genes relevant to other cancers or possibly second malignancies are not excluded.
_COHORT_MONITORING_BIOMARKERS: dict[str, frozenset[str]] = {
    "LEUKEMIA": frozenset(
        {
            # Blast burden, the AML diagnostic and remission criterion
            "BLAST CELL COUNT INCREASED",
            "BLAST CELL COUNT DECREASED",
            "MYELOBLAST COUNT INCREASED",
            "MYELOBLAST COUNT DECREASED",
            "MYELOBLAST PERCENTAGE INCREASED",
            "MYELOBLAST PERCENTAGE DECREASED",
            # Standard AML molecular risk-stratification genes
            "FLT3 GENE MUTATION",
            "WT1 GENE MUTATION",
            "ISOCITRATE DEHYDROGENASE GENE MUTATION",
            "NPM1 GENE MUTATION",
            "DNMT3A GENE MUTATION",
            "RUNX1 GENE MUTATION",
            "KMT2A GENE MUTATION",
            "TET2 GENE MUTATION",
            "TP53 GENE MUTATION",
            "C-KIT GENE MUTATION",
            "N-RAS GENE MUTATION",
            "K-RAS GENE MUTATION",
            "CALR GENE MUTATION",
        }
    ),
    # No monitoring-biomarker terms are excluded for MYELOMA or LYMPHOMA.
}


def disease_progression_terms(cohort: config.Cohort) -> set[str]:
    """Reaction terms to exclude because they are the cohort's indication or disease-status
    vocabulary. Only patterns without '%' are used, since a substring pattern is not a MedDRA
    term; a warning is printed for any other.
    """
    exact = [p for p in cohort.indication_patterns if "%" not in p]
    dropped = [p for p in cohort.indication_patterns if p not in exact]
    if dropped:
        import warnings

        warnings.warn(
            f"{cohort.name}: indication_patterns {dropped} contain a wildcard and "
            "contribute NOTHING to disease_progression_terms() (see this function's "
            "docstring) -- indication leakage from these terms into the reaction "
            "field will NOT be filtered. Use exact terms instead, as every other "
            "cohort does.",
            RuntimeWarning,
        )
    terms = {p.upper() for p in exact}
    terms.update(cohort.disease_status_map.keys())
    return terms


def excluded_reaction_terms(cohort: config.Cohort) -> set[str]:
    return (
        disease_progression_terms(cohort)
        | ADMINISTRATIVE_NOISE_TERMS
        | _COHORT_MONITORING_BIOMARKERS.get(cohort.name, frozenset())
    )


def build_event_soc_lookup(con) -> None:
    """Materializes event_soc_lookup(reaction, soc_name, hlt_name, hlgt_name)
    -- one row per PT's PRIMARY SOC (mdhier.asc column11='Y'), keyed by the
    uppercased PT name so it joins directly against
    UPPER(TRIM(reactionmeddrapt)). Column positions follow
    the official MedDRA ASCII mdhier.asc specification:
    pt_code, hlt_code, hlgt_code, soc_code, pt_name, hlt_name, hlgt_name,
    soc_name, soc_abbrev, null, pt_soc_code, primary_soc_fg, null."""
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE event_soc_lookup AS
        SELECT DISTINCT
            UPPER(TRIM(column04)) AS reaction,
            column07 AS soc_name,
            column05 AS hlt_name,
            column06 AS hlgt_name
        FROM core.meddra_hierarchy
        WHERE column11 = 'Y'
        """
    )
