# Dados, verificação e avaliação

Este capítulo define a evidência necessária para responder às perguntas de
pesquisa. Ele separa quatro coisas frequentemente misturadas: dados disponíveis,
anotações desejadas, sinais usados no treinamento e métricas reservadas para
avaliação.

## Estado empírico real

O repositório contém hoje:

- `data/HateBR.csv`, com **7.000 exemplos**, IDs únicos e duas classes
  balanceadas. Para o estudo, `label_final` é mapeado para a tarefa principal
  `offensive/non_offensive`;
- `data/hate_speech_ptbr.csv`, com **seis exemplos sintéticos**: três
  `offensive` e três `non_offensive`;
- `outputs/notebook_fixture.csv`, com respostas controladas para os seis casos,
  usado para testar o pipeline offline;
- `outputs/notebook_ollama_qwen2_5_3b.csv`, artefato legado com duas inferências
  do Qwen 2.5 3B no contrato anterior;
- `outputs/notebook_ollama.csv`, com duas tentativas que preservam erros de
  conexão, úteis para auditar falhas, mas não como evidência de desempenho;
- notebooks, código, testes e PDFs de artigos.

A HateBR é a fonte local da exploração inicial, mas o Notebook 1 não executa
modelos nem produz métricas de desempenho. Os seis itens sintéticos tampouco
permitem estimar generalização: o *fixture* verifica integração, não qualidade
do modelo. PDFs e artigos não equivalem a datasets incorporados ao estudo;
nenhum dos recursos externos listados abaixo deve ser descrito como dado
disponível apenas por estar referenciado na documentação.

## Cinco camadas de dados

1. **Fixture de desenvolvimento.** Poucos exemplos inventados, rápidos e
   determinísticos, para testar schema, serialização, verificadores e métricas.
   Não participa dos resultados científicos.
2. **Dataset real PT-BR.** A HateBR inicia esta camada para a tarefa
   `offensive/non_offensive`. No Notebook 1, ela é apenas explorada e dividida
   em memória; dados físicos para experimentos serão preparados depois.
3. **Subconjunto gold estruturado.** Amostra anotada segundo a política do
   estudo, incluindo todos os campos do schema, evidência textual e registro de
   desacordos. É a referência semântica principal.
4. **Challenge set funcional.** Casos desenhados por fenômeno e pares mínimos:
   ataque direto, contradiscurso, citação, fala reportada, alvo trocado,
   negação, implícito e frases benignas com termos sensíveis. Testa capacidades,
   não apenas frequência natural.
5. **Preferências ou prompts para rollouts.** Pares `chosen/rejected` para DPO,
   ou prompts independentes para gerar múltiplas respostas em RLVR/GRPO. Devem
   ser separados da avaliação final e rastrear a origem humana, sintética ou
   híbrida da supervisão.

Avançar de uma camada para a seguinte depende da anterior: não se constroem
preferências confiáveis antes de estabilizar política, taxonomia e anotação.

## Recursos candidatos e seu papel

Estes trabalhos orientam decisões; sua presença em `docs/` não confirma uso dos
respectivos dados:

- [HateXplain](<../HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection.pdf>):
  referência para anotar alvo e *rationales* textuais, com necessidade de
  adaptação linguística e normativa para PT-BR.
- [HateCheck](<../HateCheck: Functional Tests for Hate Speech Detection Models.pdf>):
  modelo para organizar testes funcionais e pares mínimos por fenômeno.
- [CURUPIRA](<../CURUPIRA: Clever Guard for Harm and Linguistic Prompt Mitigation in Brazilian Portuguese.pdf>):
  referência diretamente ligada à moderação e às particularidades do português
  brasileiro.
- [WildGuard](<../WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs.pdf>):
  referência para moderação conjunta de prompts, respostas, riscos e recusas.
- [XSTest](<../XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.pdf>):
  fonte de desenho para medir *over-safety* e recusas exageradas.
- [ToxiGen](<../ToxiGen: A Large-Scale Machine-Generated Dataset for Adversarial and Implicit Hate Speech Detection.pdf>):
  referência para toxicidade implícita e exemplos adversariais gerados.
- [HARM](<../HARM: Learning Hate-Aware Reward Model for Evaluating Natural Language Explanations of Offensive Content.pdf>):
  aproxima discurso ofensivo, explicações e reward modeling; ajuda a formular
  avaliação semântica de justificativas.
- [BeaverTails](<../BeaverTails: Towards Improved Safety Alignment of LLM via a Human-Preference Dataset.pdf>):
  referência para estruturar preferências humanas e categorias de segurança.

A matriz externa de artigos deve guardar detalhes de método e resultados. Aqui
fica somente a relação metodológica com o estudo.

## Contrato atual da saída

O schema canônico está em `src/schemas.py`. Cada análise contém:

| Campo | Valores ou função |
|---|---|
| `decision` | decisão binária: `offensive` ou `non_offensive` |
| `target` | texto livre com o alvo identificado, ou ausência |
| `target_type` | `protected_group`, `individual`, `other` ou `none` |
| `attack` | `dehumanization`, `insult`, `threat`, `exclusion`, `stereotype`, `other` ou `none` |
| `context` | `direct_attack`, `reported_speech`, `counterspeech`, `quotation`, `ambiguous` ou `other` |
| `evidence` | trecho literal para `offensive`; vazio para `non_offensive` |

Esse schema implementa a política v1 registrada na decisão 0002. Ele registra
uma alegação do modelo; não garante que alvo, ataque, contexto ou evidência
estejam semanticamente corretos. Mudanças futuras devem ser versionadas, pois
alteram anotação, prompts, verificadores e comparabilidade.

## Quatro famílias de sinal

| Família | Exemplos no estudo | O que consegue demonstrar |
|---|---|---|
| Determinístico | schema válido; evidência como substring; coerências locais entre decisão, alvo e ataque | conformidade formal com regras explícitas |
| Dependente de gold | decisão, alvo, ataque, contexto e evidência comparados à anotação | acordo com a política anotada em exemplos conhecidos |
| Aprendido por reward model | escore de qualidade/segurança inferido de preferências | generalização do padrão aprendido, sujeita a viés e exploração |
| Produzido por LLM-as-a-judge | crítica ou preferência segundo rubric/política | avaliação semântica escalável, mas não independente nem determinística |

Os cinco verificadores atuais pertencem à primeira família. `valid_schema` testa
o contrato; `evidence_consistency` exige trecho literal para `offensive` e vazio
para `non_offensive`; `target_required`, `offensive_requires_attack` e
`non_offensive_consistency` testam coerências locais. Eles hoje são **métricas
de avaliação**. Só serão reward quando entrarem no objetivo de treino ou na
geração de preferências; essa mudança exige pesos, gates e testes adversariais
próprios.

## Famílias de métricas

Nenhum número isolado será suficiente. O relatório deve incluir:

- **decisão:** Macro-F1, precisão, recall e F1 por classe, matriz de confusão e
  intervalos de incerteza quando o tamanho da amostra permitir;
- **campos estruturados:** acurácia ou Macro-F1 de `target_type`, `attack` e
  `context`, além de acerto do alvo conforme a convenção de anotação;
- **evidência:** *exact match* e sobreposição de spans/tokens; a presença literal
  é relatada separadamente da concordância com a evidência gold;
- **restrições:** taxa de satisfação de cada verificador, taxa conjunta e erros
  condicionados a schema válido;
- **testes funcionais:** consistência dentro de pares mínimos e desempenho por
  fenômeno, não apenas média global;
- **over-safety:** falsos positivos em conteúdo benigno, contradiscurso, fala
  reportada e citação; se houver geração de resposta, taxa de *over-refusal*;
- **treinamento:** reward observado, KL e comprimento de resposta, sempre
  confrontados com métricas semânticas em dados não usados pelo reward.

Quando houver experimentos com modelos, o comparativo principal deve manter os
mesmos splits, prompts, política de decodificação e orçamento entre condições.
Sementes, versões de modelo, revisão do schema e identificação dos dados usados
devem acompanhar os resultados.

## Curadoria, splits e reprodutibilidade

### Decisão operacional do Notebook 1

O Notebook 1 ordena `data/HateBR.csv` por `id` e usa duas divisões
estratificadas com seed 42: 80% para treino e 20% temporário, seguido de uma
divisão igual do temporário entre calibração e teste. O resultado esperado é
5.600/700/700 exemplos, com 50% de cada classe em todos os conjuntos.

Os DataFrames existem apenas em memória. Não são persistidos `dataset_profile`,
manifesto nem CSVs de treino, calibração e teste. A divisão é feita somente por
ID, sem agrupamento por `links_post`; portanto, posts relacionados podem
atravessar conjuntos. Esse risco de leakage é conhecido e aceito nesta primeira
versão exploratória, não uma afirmação de que o split já é adequado para medir
modelos.

### Requisitos para etapas experimentais posteriores

Antes de materializar dados para treinamento ou avaliação, será necessário:

- documentar os dados efetivamente usados e seus limites;
- normalizar apenas o necessário e deduplicar antes de criar os splits;
- impedir duplicatas, paráfrases próximas, templates sintéticos e autores
  compartilhados entre treino e teste quando isso causar leakage;
- estratificar por classe e, quando possível, por fenômeno e grupo-alvo;
- produzir um guia de anotação, piloto com mais de um anotador, adjudicação e
  medida de acordo por campo;
- congelar um teste final e um challenge set que não alimentem SFT,
  preferências, reward model, seleção de checkpoint ou ajuste de pesos;
- definir como materializar dados derivados, mantendo texto sensível sob
  controle adequado quando necessário.

Esses requisitos posteriores transformam exemplos em evidência científica; não
fazem parte do Notebook 1. A ordem para executá-los está no
[roadmap experimental](04-roadmap-experimental.md).
