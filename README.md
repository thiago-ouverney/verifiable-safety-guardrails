# Verifiable Safety Guardrails

Baseline observacional mínimo para investigar guardrails de segurança parcialmente
verificáveis na detecção de linguagem ofensiva em português brasileiro.

O projeto separa três etapas:

```text
texto em PT-BR -> julgamento semântico do LLM -> saída JSON estruturada
                                                -> verificadores determinísticos
                                                -> métricas
```

Esta versão não implementa treinamento, SFT, RLHF, DPO ou RLVR. Ela mede a decisão
do modelo e, separadamente, propriedades objetivas da estrutura produzida.

A documentação tem uma porta de entrada por objetivo em
[docs/](docs/README.md). A síntese acadêmica, os conceitos e o plano de
experimentos permanecem em
[docs/estudo-orientado/](docs/estudo-orientado/README.md).

## Estado do estudo

O repositório está na **fundação observacional**. A tarefa principal adotada
para a HateBR é `offensive/non_offensive`, e o Notebook 1 explora diretamente
`data/HateBR.csv` e cria, somente em memória, um split estratificado 80/10/10
por ID com seed 42. Essa primeira versão não agrupa exemplos por `links_post`
nem persiste perfil, manifesto ou CSVs derivados.

O código em `src/` usa o contrato versionado `ptbr-offensive-structured-v1`,
com decisão, alvo, ataque, contexto e evidência estruturados. O Notebook 2
executa dois GPTs distintos e o Qwen inicial de forma independente. O Notebook
3 recalcula conformidade, compara os GPTs, executa o Qwen revisor e gera o XLSX
piloto para decisão humana. O Notebook 4 valida o retorno humano antes de criar
gold estruturado e o split agrupado. Ainda não há SFT, DPO, RLHF ou RLVR em
execução. Consulte o
[estado canônico do estudo](docs/estudo-orientado/00-estado-atual.md) e o
[roadmap experimental](docs/estudo-orientado/04-roadmap-experimental.md) antes
de interpretar outputs como resultado científico.

## Estrutura

```text
.
├── Makefile                    # setup e comandos de desenvolvimento
├── data/HateBR.csv             # fonte local usada pelo Notebook 1
├── data/hate_speech_ptbr.csv  # amostra sintética mínima
├── docs/
│   ├── README.md               # portal de documentação por objetivo
│   ├── estudo-orientado/       # objetivo, dados, avaliação e roadmap
│   ├── guias/                  # runbooks operacionais reproduzíveis
│   └── experimentos/           # contexto versionável de cada rodada
├── notebooks/                 # exploração da HateBR e testes do baseline
├── outputs/                   # artefatos locais (ignorados pelo Git)
├── src/
│   ├── classify.py            # chamada ao LLM e geração do CSV enriquecido
│   ├── evaluate.py            # métricas de classificação e restrições
│   ├── schemas.py             # contrato da saída estruturada
│   └── verifiers.py           # verificadores determinísticos puros
└── AGENTS.md                   # orientações locais para o fluxo experimental
```

O split 80/10/10 do Notebook 1 é apenas diagnóstico. O split experimental
será agrupado por `links_post` e congelado antes de treino ou avaliação.

## Instalação

Requer Python 3.10 ou superior, `make` e `uv`.

```bash
make setup
source .venv/bin/activate
```

O setup cria a `.venv`, sincroniza as dependências usando `uv.lock` e copia
`.env.example` para `.env` somente quando o arquivo ainda não existe. Use
`make help` para listar os demais comandos de desenvolvimento.

O classificador aceita três provedores:

- `openai`: usa GPT pela API e exige `OPENAI_API_KEY`;
- `ollama`: usa um modelo local, sem chave e sem custo por chamada;
- `huggingface`: carrega um checkpoint do Hub diretamente em uma GPU CUDA, com
  quantização bitsandbytes em 4 ou 8 bits.

O GPT padrão é o snapshot `gpt-4o-mini-2024-07-18`, evitando que uma troca
silenciosa de alias altere o experimento. Para a opção local, instale o
[Ollama](https://ollama.com/download) e baixe o Qwen uma vez:

```bash
ollama pull qwen3:4b
```

Os padrões podem ser configurados no `.env` com `LLM_PROVIDER`, `OPENAI_MODEL`,
`OLLAMA_MODEL`, `HF_MODEL` e `HF_QUANTIZATION`. A CLI também aceita
`--provider`, `--model` e `--quantization`; o provedor, o modelo e a quantização
efetivamente usados são gravados no CSV de saída.

### GPU remota no Runpod

Para executar um checkpoint quantizado do Hugging Face em uma GPU remota, siga
o passo a passo de [Runpod com GPU via SSH](docs/runpod-ssh.md). Ele cobre chave
SSH, volume persistente, Remote SSH, instalação do extra `gpu` e execução do
notebook. No pod, prepare o ambiente com:

```bash
make setup-gpu
```

### Ollama em servidor remoto

Para executar um Qwen quantizado no Ollama de um servidor compartilhado e
conectar um notebook local por túnel SSH — ou executar o kernel no próprio
servidor — siga o guia [Ollama remoto com notebook](docs/ollama-remote-notebook.md).
O Makefile inclui comandos para instalação sem `sudo`, sessão persistente no
`tmux`, download e teste do modelo, diagnóstico da GPU e criação do túnel.

## Execução

Classifique a amostra com Qwen local pelo Ollama:

```bash
.venv/bin/vsg-classify \
  --provider ollama \
  --input data/hate_speech_ptbr.csv \
  --output outputs/classifications-qwen.csv
```

Ou use GPT com a chave configurada no `.env`:

```bash
.venv/bin/vsg-classify \
  --provider openai \
  --input data/hate_speech_ptbr.csv \
  --output outputs/classifications-gpt.csv
```

Para sobrescrever apenas o modelo do provedor escolhido:

```bash
.venv/bin/vsg-classify --provider ollama --model qwen3:4b
```

Calcule as métricas:

```bash
.venv/bin/vsg-evaluate \
  --input outputs/classifications-qwen.csv \
  --output outputs/metrics.json
```

No fluxo interativo, a avaliação opera diretamente sobre o DataFrame:

```python
from evaluate import evaluate_df

results = run_classification(...)
metrics = evaluate_df(results)
```

## Notebook 2 — anotação multimodelo independente

O arquivo
[`notebooks/entrega_2_schema_prompt.ipynb`](notebooks/entrega_2_schema_prompt.ipynb)
seleciona três itens de cada classe da HateBR e permite executar a mesma amostra
com GPT A, GPT B e Qwen inicial. As três chamadas são independentes, usam o
mesmo gold binário e ficam desativadas por padrão.

Abra o notebook com o kernel `.venv/bin/python` e execute as células em ordem.
Para habilitar cada integração, defina `RUN_NOTEBOOK_2_QWEN=true`,
`RUN_NOTEBOOK_2_GPT_A=true` e/ou `RUN_NOTEBOOK_2_GPT_B=true` antes de iniciar o
kernel. Os GPTs exigem `OPENAI_API_KEY`, `OPENAI_MODEL_A` e `OPENAI_MODEL_B` no
`.env` e enviam os seis comentários à OpenAI.

## Notebook 3 — revisão Qwen e pacote XLSX

O arquivo
[`notebooks/entrega_3_pacote_revisao_piloto.ipynb`](notebooks/entrega_3_pacote_revisao_piloto.ipynb)
combina os três CSVs do Notebook 2, recalcula verificadores, mede acordo entre
GPT A e GPT B e pode executar uma segunda passagem do Qwen sobre candidatos
anônimos. Ele grava `outputs/notebook_03/human_review_pilot_v2.xlsx`, com
validação e campos editáveis para aprovação, correção ou rejeição humana.

## Notebook 4 — validação humana e gold

O arquivo
[`notebooks/entrega_4_consolidacao_gold.ipynb`](notebooks/entrega_4_consolidacao_gold.ipynb)
trata o XLSX como entrada externa não confiável. Ele verifica IDs, hashes,
colunas imutáveis e decisões humanas antes de materializar o gold estruturado e
o split agrupado por `links_post`.

O passo a passo completo de configuração, execução e validação está no
[runbook dos Notebooks 2–4](docs/guias/notebooks-2-4-multimodelo/README.md).

## Schema da análise

Cada texto deve produzir exatamente:

```json
{
  "target": "grupo ou indivíduo identificado",
  "target_type": "protected_group | individual | other | none",
  "attack": "dehumanization | insult | threat | exclusion | stereotype | other | none",
  "evidence": "trecho literal do texto que sustenta a decisão",
  "context": "direct_attack | reported_speech | counterspeech | quotation | ambiguous | other",
  "decision": "offensive | non_offensive"
}
```

Para `offensive`, o prompt exige que `evidence` seja uma cópia contígua,
literal e não vazia do texto. Para `non_offensive`, exige `evidence=""`.
Menções, citações, discurso reportado e contradiscurso devem ser diferenciados
de endosso a um ataque.

## Verificadores

Todos os verificadores são funções determinísticas e não chamam outro LLM:

- `valid_schema`: o JSON contém exatamente os campos e enums esperados;
- `evidence_consistency`: exige evidência literal para `offensive` e evidência
  vazia para `non_offensive`;
- `target_required`: se `attack != none`, há `target` não vazio e
  `target_type != none`;
- `offensive_requires_attack`: se `decision == offensive`, então
  `attack != none`;
- `non_offensive_consistency`: rejeita `non_offensive` quando a própria
  estrutura descreve um ataque direto. Ataques citados, reportados ou
  contestados continuam possíveis.

Uma saída inválida no schema recebe `false` nos demais verificadores. Isso evita
que respostas não avaliáveis inflem artificialmente as taxas de satisfação.

O CSV final preserva o texto, o label humano (`gold`), o provedor, o modelo, a
resposta bruta, a análise achatada, eventuais erros e o resultado de cada
restrição. Assim, uma falha do modelo ou uma recusa não interrompe o lote e
permanece auditável.

## Métricas

`evaluate.py` gera um JSON com:

- accuracy e Macro-F1 para `offensive` e `non_offensive`;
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
estar preenchido e ainda estar errado. A amostra sintética e o smoke test de
seis itens servem apenas para exercitar o pipeline. Eles não produzem, por si
só, resultados científicos.
