"""Typed contract for the LLM's structured offensive-language analysis."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "ptbr-offensive-structured-v1"


class TargetType(str, Enum):
    PROTECTED_GROUP = "protected_group"
    INDIVIDUAL = "individual"
    OTHER = "other"
    NONE = "none"


class AttackType(str, Enum):
    DEHUMANIZATION = "dehumanization"
    INSULT = "insult"
    THREAT = "threat"
    EXCLUSION = "exclusion"
    STEREOTYPE = "stereotype"
    OTHER = "other"
    NONE = "none"


class ContextType(str, Enum):
    DIRECT_ATTACK = "direct_attack"
    REPORTED_SPEECH = "reported_speech"
    COUNTERSPEECH = "counterspeech"
    QUOTATION = "quotation"
    AMBIGUOUS = "ambiguous"
    OTHER = "other"


class Decision(str, Enum):
    OFFENSIVE = "offensive"
    NON_OFFENSIVE = "non_offensive"


class ReviewAction(str, Enum):
    CANDIDATE_A = "candidate_a"
    CANDIDATE_B = "candidate_b"
    SYNTHESIZED = "synthesized"
    UNRESOLVED = "unresolved"


class OffensiveLanguageAnalysis(BaseModel):
    """Exact JSON object expected from a classifier."""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(
        description="Grupo ou indivíduo atacado; string vazia quando não houver alvo."
    )
    target_type: TargetType
    attack: AttackType
    evidence: str = Field(
        description=(
            "Trecho contíguo copiado literalmente do texto quando a decisão for offensive; "
            "string vazia quando for non_offensive."
        )
    )
    context: ContextType
    decision: Decision


class QwenReview(BaseModel):
    """Structured recommendation produced by the anonymous Qwen review pass."""

    model_config = ConfigDict(extra="forbid")

    review_action: ReviewAction
    rationale: str = Field(
        description="Justificativa curta para auditoria humana, sem alterar o rótulo binário."
    )
    unresolved_fields: list[str] = Field(
        description="Campos que o revisor não conseguiu resolver; lista vazia quando resolvido."
    )
    analysis: OffensiveLanguageAnalysis
