"""Typed contract for the LLM's structured hate-speech analysis."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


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
    HATE = "hate"
    NON_HATE = "non_hate"


class HateSpeechAnalysis(BaseModel):
    """Exact JSON object expected from a classifier."""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(
        description="Grupo ou indivíduo atacado; string vazia quando não houver alvo."
    )
    target_type: TargetType
    attack: AttackType
    evidence: str = Field(description="Trecho contíguo copiado literalmente do texto de entrada.")
    context: ContextType
    decision: Decision
