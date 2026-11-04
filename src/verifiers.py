"""Deterministic, side-effect-free checks for structured model outputs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import ValidationError

from schemas import (
    AttackType,
    ContextType,
    Decision,
    OffensiveLanguageAnalysis,
    TargetType,
)


@dataclass(frozen=True)
class VerificationResult:
    """Validated analysis plus one Boolean signal per constraint."""

    analysis: OffensiveLanguageAnalysis | None
    valid_schema: bool
    evidence_consistency: bool
    target_required: bool
    offensive_requires_attack: bool
    non_offensive_consistency: bool
    schema_error: str = ""

    @property
    def all_constraints_pass(self) -> bool:
        return all(
            (
                self.valid_schema,
                self.evidence_consistency,
                self.target_required,
                self.offensive_requires_attack,
                self.non_offensive_consistency,
            )
        )

    def checks_dict(self) -> dict[str, bool]:
        values = asdict(self)
        values.pop("analysis")
        values.pop("schema_error")
        values["all_constraints_pass"] = self.all_constraints_pass
        return values


def _validate(
    raw_output: str | Mapping[str, Any] | OffensiveLanguageAnalysis,
) -> OffensiveLanguageAnalysis:
    if isinstance(raw_output, OffensiveLanguageAnalysis):
        return raw_output
    if isinstance(raw_output, str):
        return OffensiveLanguageAnalysis.model_validate_json(raw_output)
    if isinstance(raw_output, Mapping):
        return OffensiveLanguageAnalysis.model_validate(dict(raw_output))
    raise TypeError("A saída deve ser JSON em string ou um objeto mapeável.")


def verify_output(
    text: str,
    raw_output: str | Mapping[str, Any] | OffensiveLanguageAnalysis | None,
) -> VerificationResult:
    """Run every verifier, treating a schema-invalid output as unevaluable.

    Exact substring matching is intentional: normalization would weaken the
    grounding guarantee and make the signal harder to audit.
    """

    try:
        if raw_output is None:
            raise TypeError("Nenhuma saída foi produzida pelo modelo.")
        analysis = _validate(raw_output)
    except (ValidationError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return VerificationResult(
            analysis=None,
            valid_schema=False,
            evidence_consistency=False,
            target_required=False,
            offensive_requires_attack=False,
            non_offensive_consistency=False,
            schema_error=str(exc),
        )

    evidence_consistency = (
        bool(analysis.evidence) and analysis.evidence in text
        if analysis.decision is Decision.OFFENSIVE
        else analysis.evidence == ""
    )
    target_required = analysis.attack is AttackType.NONE or (
        bool(analysis.target.strip()) and analysis.target_type is not TargetType.NONE
    )
    offensive_requires_attack = (
        analysis.decision is not Decision.OFFENSIVE or analysis.attack is not AttackType.NONE
    )

    # A direct attack contradicts a non-offensive decision regardless of target type.
    # Quotation, reported speech and counterspeech deliberately remain possible.
    contradictory_non_offensive = (
        analysis.decision is Decision.NON_OFFENSIVE
        and analysis.context is ContextType.DIRECT_ATTACK
        and analysis.attack is not AttackType.NONE
    )

    return VerificationResult(
        analysis=analysis,
        valid_schema=True,
        evidence_consistency=evidence_consistency,
        target_required=target_required,
        offensive_requires_attack=offensive_requires_attack,
        non_offensive_consistency=not contradictory_non_offensive,
    )
