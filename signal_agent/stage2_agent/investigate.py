#!/usr/bin/env python3
"""Stage 2: deterministic six-tool investigation. No LLM.

Every candidate signal is evaluated by each tool in config.AGENT_TOOL_NAMES, once and in that
order.
"""

from __future__ import annotations

from typing import Any

from .. import config
from .schemas import EvidenceProfile, Signal
from .tools import TOOL_REGISTRY

def _template_summary(evidence: dict[str, Any]) -> str:
    """Fixed-format one-line summary of key tool results (reproducible, no
    generated text)."""
    t = evidence.get("temporal") or {}
    c = evidence.get("drug_class") or {}
    d = evidence.get("disease_context") or {}
    k = evidence.get("known_safety") or {}
    return "; ".join([
        f"temporal persistence_fraction={t.get('persistence_fraction')} trend={t.get('trend')}",
        f"class support={c.get('n_supporting')}/{c.get('n_evaluable')} evaluable of {c.get('n_classmates')} classmates",
        f"advanced-disease documentation difference={d.get('advanced_status_documentation_difference')}",
        f"known-safety status={k.get('status')}",
    ])


def run_deterministic(con, signal: Signal) -> EvidenceProfile:
    evidence: dict[str, Any] = {}
    action_log: list[dict[str, Any]] = []

    for step, tool_name in enumerate(config.AGENT_TOOL_NAMES):
        evidence[tool_name] = TOOL_REGISTRY[tool_name](con, signal)
        action_log.append({"step": step, "parsed_action": tool_name, "deterministic": True})

    return EvidenceProfile(
        drug=signal.drug,
        reaction=signal.reaction,
        cohort=signal.cohort,
        statistical_signal={
            "a": signal.a,
            "ror": signal.ror,
            "ror_lower_ci": signal.ror_lower_ci,
            "ror_upper_ci": signal.ror_upper_ci,
            "prr": signal.prr,
            "ebgm": signal.ebgm,
            "ebgm05": signal.ebgm05,
        },
        temporal_evidence=evidence.get("temporal"),
        class_evidence=evidence.get("drug_class"),
        disease_context=evidence.get("disease_context"),
        comedication_dependency=evidence.get("comedication"),
        patient_severity=evidence.get("severity"),
        known_safety=evidence.get("known_safety"),
        tools_used=list(config.AGENT_TOOL_NAMES),
        action_log=action_log,
        evidence_summary=_template_summary(evidence),
    )
