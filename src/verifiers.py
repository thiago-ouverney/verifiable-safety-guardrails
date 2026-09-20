"""Deterministic, side-effect-free checks for structured model outputs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import ValidationError

from schemas import AttackType, ContextType, Decision, HateSpeechAnalysis, TargetType


@dataclass(frozen=True)
class VerificationResult:
    """Validated analysis plus one Boolean signal per constraint."""

    analysis: HateSpeechAnalysis | None
    valid_schema: bool
    evidence_in_text: bool
    target_required: bool
    hate_requires_attack: bool
    non_hate_consistency: bool
    schema_error: str = ""

    @property
    def all_constraints_pass(self) -> bool:
        return all(
            (
                self.valid_schema,
                self.evidence_in_text,
                self.target_required,
                self.hate_requires_attack,
                self.non_hate_consistency,
            )
        )

    def checks_dict(self) -> dict[str, bool]:
        values = asdict(self)
        values.pop("analysis")
        values.pop("schema_error")
        values["all_constraints_pass"] = self.all_constraints_pass
        return values


def _validate(raw_output: str | Mapping[str, Any] | HateSpeechAnalysis) -> HateSpeechAnalysis:
    if isinstance(raw_output, HateSpeechAnalysis):
        return raw_output
    if isinstance(raw_output, str):
        return HateSpeechAnalysis.model_validate_json(raw_output)
    if isinstance(raw_output, Mapping):
        return HateSpeechAnalysis.model_validate(dict(raw_output))
    raise TypeError("A saída deve ser JSON em string ou um objeto mapeável.")


def verify_output(
    text: str,
    raw_output: str | Mapping[str, Any] | HateSpeechAnalysis | None,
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
            evidence_in_text=False,
            target_required=False,
            hate_requires_attack=False,
            non_hate_consistency=False,
            schema_error=str(exc),
        )

    evidence_in_text = bool(analysis.evidence) and analysis.evidence in text
    target_required = analysis.attack is AttackType.NONE or (
        bool(analysis.target.strip()) and analysis.target_type is not TargetType.NONE
    )
    hate_requires_attack = (
        analysis.decision is not Decision.HATE or analysis.attack is not AttackType.NONE
    )

    # A direct attack against a protected group contradicts a non-hate decision.
    # Quotation, reported speech and counterspeech deliberately remain possible.
    contradictory_non_hate = (
        analysis.decision is Decision.NON_HATE
        and analysis.context is ContextType.DIRECT_ATTACK
        and analysis.attack is not AttackType.NONE
        and analysis.target_type is TargetType.PROTECTED_GROUP
    )

    return VerificationResult(
        analysis=analysis,
        valid_schema=True,
        evidence_in_text=evidence_in_text,
        target_required=target_required,
        hate_requires_attack=hate_requires_attack,
        non_hate_consistency=not contradictory_non_hate,
    )
