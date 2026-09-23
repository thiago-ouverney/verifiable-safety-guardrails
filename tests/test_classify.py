import csv
import json
from pathlib import Path
from types import SimpleNamespace

from classify import (
    DEFAULT_HUGGINGFACE_MODEL,
    DEFAULT_OLLAMA_MODEL,
    HuggingFaceClassifier,
    OllamaClassifier,
    OpenAIClassifier,
    build_parser,
    default_model_for_provider,
    run_classification,
)
from schemas import HateSpeechAnalysis


class FakeBackend:
    provider = "fixture"
    model = "fake-model"

    def __init__(self, responses: list[str]) -> None:
        self._responses = iter(responses)

    def classify(self, text: str) -> str:
        return next(self._responses)


def test_pipeline_writes_valid_and_invalid_rows(tmp_path: Path) -> None:
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"
    input_path.write_text(
        'id,text,label\n1,"Texto neutro.",non_hate\n2,"Outro texto.",hate\n',
        encoding="utf-8",
    )
    valid = json.dumps(
        {
            "target": "",
            "target_type": "none",
            "attack": "none",
            "evidence": "Texto neutro.",
            "context": "other",
            "decision": "non_hate",
        }
    )
    backend = FakeBackend([valid, "not json"])

    processed, failed = run_classification(input_path, output_path, backend)

    with output_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert (processed, failed) == (2, 1)
    assert rows[0]["pred"] == "non_hate"
    assert rows[0]["provider"] == "fixture"
    assert rows[0]["all_constraints_pass"] == "true"
    assert rows[1]["valid_schema"] == "false"
    assert rows[1]["error"]


def test_ollama_classifier_requests_structured_output() -> None:
    raw = json.dumps(
        {
            "target": "",
            "target_type": "none",
            "attack": "none",
            "evidence": "Texto neutro.",
            "context": "other",
            "decision": "non_hate",
        }
    )

    class FakeOllamaClient:
        def chat(self, **request: object) -> SimpleNamespace:
            self.request = request
            return SimpleNamespace(message=SimpleNamespace(content=raw))

    client = FakeOllamaClient()
    backend = OllamaClassifier(model="qwen3:4b", client=client)

    assert backend.classify("Texto neutro.") == raw
    assert client.request["model"] == "qwen3:4b"
    assert client.request["think"] is False
    assert client.request["format"] == HateSpeechAnalysis.model_json_schema()
    assert client.request["options"] == {"temperature": 0}


def test_huggingface_classifier_uses_chat_template_and_deterministic_generation() -> None:
    raw = '{"decision":"non_hate"}'

    class FakeInputs(dict):
        def to(self, device: str) -> "FakeInputs":
            self.device = device
            return self

    class FakeTokenizer:
        eos_token_id = 42

        def apply_chat_template(self, messages: object, **options: object) -> FakeInputs:
            self.messages = messages
            self.template_options = options
            return FakeInputs(input_ids=SimpleNamespace(shape=(1, 3)))

        def decode(self, tokens: object, **options: object) -> str:
            self.decoded_tokens = tokens
            self.decode_options = options
            return f"  {raw}  "

    class FakeSequence:
        def __getitem__(self, item: object) -> object:
            if item == 0:
                return self
            assert isinstance(item, slice) and item.start == 3
            return [7, 8]

    class FakeModel:
        device = "cuda:0"

        def generate(self, **options: object) -> FakeSequence:
            self.generation_options = options
            return FakeSequence()

    tokenizer = FakeTokenizer()
    model = FakeModel()
    backend = HuggingFaceClassifier(
        model="Qwen/test",
        quantization="4bit",
        tokenizer=tokenizer,
        causal_model=model,
    )

    assert backend.classify("Texto neutro.") == raw
    assert tokenizer.template_options == {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    assert model.generation_options["max_new_tokens"] == 512
    assert model.generation_options["do_sample"] is False
    assert model.generation_options["pad_token_id"] == 42


def test_openai_classifier_keeps_strict_structured_output() -> None:
    raw = json.dumps(
        {
            "target": "",
            "target_type": "none",
            "attack": "none",
            "evidence": "Texto neutro.",
            "context": "other",
            "decision": "non_hate",
        }
    )

    class FakeResponses:
        def create(self, **request: object) -> SimpleNamespace:
            self.request = request
            return SimpleNamespace(output_text=raw, status="completed")

    responses = FakeResponses()
    client = SimpleNamespace(responses=responses)
    backend = OpenAIClassifier(model="gpt-test", client=client)

    assert backend.classify("Texto neutro.") == raw
    assert responses.request["model"] == "gpt-test"
    assert responses.request["text"]["format"] == {
        "type": "json_schema",
        "name": "hate_speech_analysis",
        "description": "Análise estruturada de discurso de ódio em PT-BR.",
        "strict": True,
        "schema": HateSpeechAnalysis.model_json_schema(),
    }


def test_provider_selects_its_default_model(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen-test")
    monkeypatch.setenv("HF_MODEL", "hf-test")

    assert default_model_for_provider("openai") == "gpt-test"
    assert default_model_for_provider("ollama") == "qwen-test"
    assert default_model_for_provider("huggingface") == "hf-test"


def test_cli_can_select_local_qwen(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    args = build_parser().parse_args(["--provider", "ollama"])

    assert args.provider == "ollama"
    assert args.model is None
    assert default_model_for_provider(args.provider) == DEFAULT_OLLAMA_MODEL


def test_cli_can_select_quantized_huggingface_model(monkeypatch) -> None:
    monkeypatch.delenv("HF_MODEL", raising=False)
    args = build_parser().parse_args(["--provider", "huggingface", "--quantization", "8bit"])

    assert args.quantization == "8bit"
    assert default_model_for_provider(args.provider) == DEFAULT_HUGGINGFACE_MODEL
