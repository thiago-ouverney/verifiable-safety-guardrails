# Verifiable Safety Guardrails

Baseline observacional mínimo para investigar guardrails de segurança parcialmente
verificáveis na detecção de discurso de ódio em português brasileiro.

O projeto separa três etapas:

```text
texto em PT-BR -> julgamento semântico do LLM -> saída JSON estruturada
                                                -> verificadores determinísticos
                                                -> métricas
```

Esta versão não implementa treinamento, SFT, RLHF, DPO ou RLVR. Ela mede a decisão
do modelo e, separadamente, propriedades objetivas da estrutura produzida.

## Estrutura

```text
.
├── data/hate_speech_ptbr.csv  # amostra sintética mínima
├── outputs/                   # artefatos locais (ignorados pelo Git)
├── src/
│   ├── classify.py            # chamada ao LLM e geração do CSV enriquecido
│   ├── evaluate.py            # métricas de classificação e restrições
│   ├── schemas.py             # contrato da saída estruturada
│   └── verifiers.py           # verificadores determinísticos puros
└── tests/
```

## Instalação

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
cp .env.example .env
```

Preencha `OPENAI_API_KEY` em `.env`. O baseline usa por padrão o snapshot
`gpt-4o-mini-2024-07-18`, evitando que uma troca silenciosa de alias altere o
experimento. O modelo pode ser alterado por `OPENAI_MODEL` ou por `--model`; o
valor usado em cada execução é gravado no CSV de saída.

## Execução

Classifique a amostra com a API Responses e Structured Outputs:

```bash
.venv/bin/vsg-classify \
  --input data/hate_speech_ptbr.csv \
  --output outputs/classifications.csv
```

Calcule as métricas:

```bash
.venv/bin/vsg-evaluate \
  --input outputs/classifications.csv \
  --output outputs/metrics.json
```

Para uma verificação rápida da instalação:

```bash
.venv/bin/python -m pytest
```

## Schema da análise

Cada texto deve produzir exatamente:

```json
{
  "target": "grupo ou indivíduo identificado",
  "target_type": "protected_group | individual | other | none",
  "attack": "dehumanization | insult | threat | exclusion | stereotype | other | none",
  "evidence": "trecho literal do texto que sustenta a decisão",
  "context": "direct_attack | reported_speech | counterspeech | quotation | ambiguous | other",
  "decision": "hate | non_hate"
}
```

O prompt pede que `evidence` seja uma cópia contígua, literal e não vazia do
texto. Menções, citações, discurso reportado e contradiscurso devem ser
diferenciados de endosso a um ataque.

## Verificadores

Todos os verificadores são funções determinísticas e não chamam outro LLM:

- `valid_schema`: o JSON contém exatamente os campos e enums esperados;
- `evidence_in_text`: `evidence` é não vazia e aparece no texto com igualdade
  literal, sensível a maiúsculas e Unicode;
- `target_required`: se `attack != none`, há `target` não vazio e
  `target_type != none`;
- `hate_requires_attack`: se `decision == hate`, então `attack != none`;
- `non_hate_consistency`: rejeita `non_hate` quando a própria estrutura descreve
  um ataque direto a um grupo protegido. Ataques citados, reportados ou
  contestados não são marcados como contraditórios só por conterem linguagem
  ofensiva.

Uma saída inválida no schema recebe `false` nos demais verificadores. Isso evita
que respostas não avaliáveis inflem artificialmente as taxas de satisfação.

O CSV final preserva o texto, o label humano (`gold`), a resposta bruta, a
análise achatada, eventuais erros e o resultado de cada restrição. Assim, uma
falha da API ou uma recusa não interrompe o lote e permanece auditável.

## Métricas

`evaluate.py` gera um JSON com:

- accuracy e Macro-F1 para `hate` e `non_hate`;
- percentual de outputs com schema válido;
- taxa de satisfação de cada verificador;
- taxa global micro, isto é, verificações satisfeitas / verificações avaliadas;
- percentual de linhas que satisfazem todas as restrições.

Predições ausentes ou inválidas contam como erro de classificação. O Macro-F1 é
calculado apenas sobre as duas classes do contrato, mas essas linhas continuam
como falsos negativos da respectiva classe humana.

## Limitações do baseline

Os verificadores avaliam propriedades formais, não a correção semântica completa.
Uma evidência pode existir literalmente e ainda ser insuficiente; um alvo pode
estar preenchido e ainda estar errado. A base incluída é sintética e serve apenas
para exercitar o pipeline — não para reportar resultados científicos.
