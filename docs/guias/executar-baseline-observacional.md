# Executar o baseline observacional

> **Objetivo:** executar a classificação estruturada e separar métricas
> semânticas das verificações determinísticas.
>
> **Resultado esperado:** um CSV local de inferência e um JSON de métricas,
> ambos associados a uma configuração identificável. Isso não produz, por si
> só, um resultado científico.

## Pré-requisitos

- ambiente configurado com `make setup`;
- para OpenAI, `OPENAI_API_KEY` no `.env`;
- para Ollama, servidor e modelo disponíveis; consulte o
  [guia remoto](../ollama-remote-notebook.md) quando aplicável.

## 1. Validar o fluxo sem chamar um modelo

Abra `notebooks/verifiable_safety_guardrails.example.ipynb`, mantenha
`RUN_LLM = False` e execute as células em ordem. O notebook usa respostas
controladas para exercitar serialização, verificadores e avaliação.

O fixture é uma checagem de integração. Não reporte as métricas dessa etapa como
desempenho de modelo.

## 2. Rodar uma inferência controlada

Para uma rodada pequena com Ollama:

```bash
.venv/bin/vsg-classify \
  --provider ollama \
  --input data/hate_speech_ptbr.csv \
  --output outputs/classifications-<run-id>.csv
```

Para OpenAI, troque apenas o provedor e mantenha o modelo registrado na saída:

```bash
.venv/bin/vsg-classify \
  --provider openai \
  --input data/hate_speech_ptbr.csv \
  --output outputs/classifications-<run-id>.csv
```

Use um identificador estável em `<run-id>`; não sobrescreva outputs de uma
rodada que será comparada depois.

## 3. Calcular e interpretar métricas

```bash
.venv/bin/vsg-evaluate \
  --input outputs/classifications-<run-id>.csv \
  --output outputs/metrics-<run-id>.json
```

Leia separadamente:

- classificação (`accuracy` e Macro-F1), que só ganha significado contra gold
  independente;
- validade do schema e taxa de cada verificador, que medem propriedades
  formais;
- taxa conjunta de restrições, que não demonstra correção semântica.

## 4. Registrar a rodada

Antes de comparar ou citar uma execução, crie uma entrada no
[registro de experimentos](../experimentos/README.md) contendo, ao menos,
versão do código, input, modelo, prompt/schema, parâmetros de geração,
local/hardware e conclusão. Não versione o CSV se ele contiver textos ou
respostas sensíveis.

## Falhas comuns

- **Schema válido com decisão errada:** é esperado que os verificadores não
  detectem todo erro semântico; registre como análise de erro.
- **Falha de conexão Ollama:** registre a tentativa e consulte o guia de
  ambiente, sem transformá-la em exemplo de desempenho.
- **Resultado em apenas seis itens:** use-o para depurar o fluxo, nunca para
  comparar modelos ou validar a hipótese do estudo.
