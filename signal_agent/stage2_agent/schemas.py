#!/usr/bin/env python3
"""Records passed between Stage 1 and Stage 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Signal:
    """One candidate drug-event pair from Stage 1."""

    drug: str
    drug_class: str
    reaction: str
    cohort: str
    a: int
    ror: float
    ror_lower_ci: float
    ror_upper_ci: float
    prr: float
    ebgm: float
    ebgm05: float

    @property
    def signal_id(self) -> str:
        # Cohort-qualified, because a drug can be a target in more than one cohort.
        return f"{self.cohort}::{self.drug}::{self.reaction}"

    @classmethod
    def from_candidate_dict(cls, d: dict) -> "Signal":
        return cls(
            drug=d["drug"],
            drug_class=d["drug_class"],
            reaction=d["reaction"],
            cohort=d["cohort"],
            a=d["a"],
            ror=d["ror"],
            ror_lower_ci=d["ror_lower_ci"],
            ror_upper_ci=d["ror_upper_ci"],
            prr=d["prr"],
            ebgm=d["ebgm"],
            ebgm05=d["ebgm05"],
        )


@dataclass
class EvidenceProfile:
    """The Stage 2 record for one signal."""

    drug: str
    reaction: str
    cohort: str
    statistical_signal: dict[str, Any]
    temporal_evidence: dict[str, Any] | None
    class_evidence: dict[str, Any] | None
    disease_context: dict[str, Any] | None
    comedication_dependency: dict[str, Any] | None
    patient_severity: dict[str, Any] | None
    known_safety: dict[str, Any] | None
    tools_used: list[str]
    action_log: list[dict[str, Any]]
    evidence_summary: str

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)
