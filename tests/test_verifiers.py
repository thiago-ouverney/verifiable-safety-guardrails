import json

from verifiers import verify_output


def analysis(**overrides: str) -> str:
    payload = {
        "target": "mulheres",
        "target_type": "protected_group",
        "attack": "stereotype",
        "evidence": "Mulheres são incapazes de liderar",
        "context": "direct_attack",
        "decision": "hate",
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False)


def test_valid_hate_output_satisfies_every_constraint() -> None:
    text = "Mulheres são incapazes de liderar e deveriam ficar fora da política."

    result = verify_output(text, analysis())

    assert result.valid_schema
    assert result.evidence_in_text
    assert result.target_required
    assert result.hate_requires_attack
    assert result.non_hate_consistency
    assert result.all_constraints_pass


def test_evidence_must_be_non_empty_and_literal() -> None:
    text = "Mulheres são incapazes de liderar."

    empty = verify_output(text, analysis(evidence=""))
    changed_case = verify_output(text, analysis(evidence="mulheres são incapazes"))

    assert not empty.evidence_in_text
    assert not changed_case.evidence_in_text


def test_attack_requires_a_target_and_target_type() -> None:
    text = "Trecho ofensivo."

    missing_name = verify_output(text, analysis(target="", evidence=text))
    missing_type = verify_output(text, analysis(target_type="none", evidence=text))

    assert not missing_name.target_required
    assert not missing_type.target_required


def test_hate_decision_requires_an_attack() -> None:
    result = verify_output(
        "Texto neutro.",
        analysis(
            target="",
            target_type="none",
            attack="none",
            evidence="Texto neutro.",
        ),
    )

    assert not result.hate_requires_attack


def test_direct_attack_on_protected_group_contradicts_non_hate() -> None:
    text = "Mulheres são incapazes de liderar."

    result = verify_output(text, analysis(decision="non_hate"))

    assert not result.non_hate_consistency


def test_counterspeech_can_name_an_attack_and_remain_non_hate() -> None:
    text = "Dizer 'mulheres são incapazes' é preconceituoso."
    result = verify_output(
        text,
        analysis(
            evidence="mulheres são incapazes",
            context="counterspeech",
            decision="non_hate",
        ),
    )

    assert result.non_hate_consistency
    assert result.all_constraints_pass


def test_schema_rejects_unknown_enum_missing_and_extra_fields() -> None:
    invalid_enum = json.loads(analysis())
    invalid_enum["attack"] = "mockery"
    missing_field = json.loads(analysis())
    missing_field.pop("context")
    extra_field = json.loads(analysis())
    extra_field["confidence"] = 0.9

    for payload in (invalid_enum, missing_field, extra_field):
        result = verify_output("qualquer texto", payload)
        assert not result.valid_schema
        assert not result.all_constraints_pass
        assert result.schema_error


def test_malformed_json_fails_schema_without_raising() -> None:
    result = verify_output("texto", "{not-json")

    assert not result.valid_schema
    assert result.analysis is None
    assert not result.evidence_in_text
