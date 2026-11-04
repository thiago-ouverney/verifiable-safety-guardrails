# Plano técnico dos notebooks — Guard model auditável em PT-BR

> **Fonte de verdade local.** Este arquivo é o plano técnico canônico do
> projeto. O [Google Docs](https://docs.google.com/document/d/15p8MpX0OUS5PL66i9hJVzWHBh-n2bfkZOTu6KgJ6dVc/edit?usp=drivesdk)
> é um espelho para leitura e colaboração. Toda mudança deve ser feita aqui
> primeiro e refletida no Google Docs na mesma tarefa.

Última sincronização verificada: 2026-11-04.

## Como manter esta documentação

1. Leia este arquivo antes de alterar o planejamento, os contratos ou a ordem
   dos notebooks.
2. Faça a mudança primeiro neste arquivo.
3. Replique a mesma mudança na aba correspondente do Google Docs.
4. Leia novamente os dois locais e confira títulos, decisões, entradas,
   saídas, dependências e gates.
5. Só declare a atualização concluída quando os dois locais estiverem
   sincronizados.

Se houver divergência, este arquivo prevalece. O Google Docs deve ser ajustado
para refletir o conteúdo local. Uma indisponibilidade do Google Docs deve ser
registrada como pendência de sincronização, nunca ignorada.

## Objetivo

Validar de forma incremental um fluxo auditável para a HateBR: explorar a
fonte, estabilizar o contrato estruturado, obter propostas independentes de
dois modelos GPT e do Qwen, medir conformidade, apresentar os dois candidatos
GPT de forma anônima e montar um pacote pequeno de decisão humana. A anotação
só é ampliada depois de o piloto demonstrar que a taxonomia, os verificadores e
a interface humana funcionam.

## Arquitetura atual

1. **Notebook 1 — Exploração inicial:** auditar a HateBR e validar um split
   simples, estratificado e reproduzível somente em memória.
2. **Notebook 2 — Anotação multimodelo independente:** validar o mesmo contrato
   em uma amostra pequena com dois modelos GPT distintos e uma execução inicial
   do Qwen, sem que um modelo veja a resposta dos demais.
3. **Notebook 3 — Conformidade e pacote humano:** verificar cada proposta,
   comparar GPT A e GPT B por campo, anonimizar os dois candidatos e gerar um
   XLSX para seleção ou síntese humana, sem uma segunda passagem do Qwen.
4. **Gate externo — Validação humana piloto:** aprovar, corrigir ou rejeitar
   cada linha do XLSX e decidir se a anotação deve ser ampliada.
5. **Notebook 4 — Gold e splits experimentais:** validar o retorno humano e
   congelar o split agrupado por `links_post` antes de treino ou avaliação.
6. **Notebook 5 — Modelos abertos:** executar baselines e pós-treinamento
   somente com modelos abertos.
7. **Notebook 6 — Avaliação e release:** comparar as condições no teste,
   analisar erros e empacotar o modelo selecionado.

```text
HateBR → N1 exploração → N2 GPT A + GPT B + Qwen inicial independentes
      → N3 verificadores + acordo GPT + candidatos A/B → XLSX humano
      → revisão humana + decisão de escala
      → N4 gold disponível + split agrupado congelado
      → N5 modelos abertos → N6 avaliação e release
```

## Decisões metodológicas fixadas

- `label_final` da HateBR é aceito como gold binário:
  `0 = non_offensive` e `1 = offensive`.
- `target`, `target_type`, `attack`, `context` e `evidence` tornam-se gold
  estruturado somente depois da confirmação humana.
- O schema executável é `ptbr-offensive-structured-v1`, definido em
  `src/schemas.py`; o plano não mantém um segundo schema concorrente.
- O Notebook 2 executa dois modelos GPT com IDs distintos e o Qwen inicial de
  forma independente. Todos recebem o mesmo texto, o mesmo `gold_label` binário
  e o mesmo contrato estruturado; nenhum vê respostas de outro modelo.
- O `gold_label` não entra em votação. Os modelos propõem `target`,
  `target_type`, `attack`, `context` e `evidence`; qualquer `decision`
  divergente do gold é uma falha de conformidade.
- Dois GPTs não formam maioria. Concordância por campo é registrada como acordo;
  divergência permanece `unresolved` até a decisão humana.
- O Qwen inicial permanece como terceira anotação independente e como
  diagnóstico de integração. Ele não recomenda, seleciona nem preenche o gold.
- O humano recebe Candidato A e Candidato B em ordem determinada pelo ID e
  registra `candidate_a`, `candidate_b`, `human_synthesis` ou `none`.
- Somente a aprovação ou correção humana cria gold estruturado.
- O XLSX preserva colunas imutáveis de origem/modelos e oferece
  `human_review_status`, `human_ok`, `human_selected_candidate`, campos
  `human_*` e notas como área editável.
- A confirmação humana começa por um piloto. A cobertura das 7.000 linhas só
  será assumida após uma decisão explícita de escala.
- A rodada de seis casos validou o mecanismo técnico. A primeira ampliação
  metodológica foi fixada em 80 casos, balanceados em 40 por classe, escolhidos
  somente dos splits congelados de `train` e `calibration`, com diversidade de
  `links_post`; o `test` permanece bloqueado.
- Depois do Notebook 4, treinamento, inferência, comparação e publicação usam
  apenas modelos abertos.
- O split simples do Notebook 1 é diagnóstico e não pode ser usado como
  protocolo final de comparação.
- O split experimental agrupado por `links_post` é criado e congelado no
  Notebook 4, antes de qualquer treinamento ou avaliação comparável.
- `calibration` orienta seleção de configuração. `test` permanece bloqueado
  até a avaliação final.
- `evidence` é um trecho literal e contíguo do texto; pode ser vazio em
  `non_offensive` quando a política permitir.
- O acompanhamento é feito por estado, artefato, dependência e gate, sem
  compromisso com datas neste plano.

## Acompanhamento atual

- **Concluído — Exploração inicial:** o Notebook 1 valida as 7.000 linhas e o
  split simples 80/10/10 em memória, com a limitação de leakage documentada.
- **Implementado — Anotação multimodelo:** o Notebook 2 executa dois GPTs
  distintos e o Qwen inicial sob o mesmo contrato, com chamadas desativadas por
  padrão. A execução anterior com um GPT e Qwen é legado.
- **Implementado — Decisão humana direta:** o Notebook 3 separa verificadores
  determinísticos, acordo GPT A/B e candidatos anônimos e gera o XLSX humano
  protegido sem Qwen revisor. O contrato `human-review-v2` permanece como
  legado do piloto de seis casos; `pilot_080` usa `human-review-v3`.
- **Implementado — Ingestão validada:** o Notebook 4 bloqueia `pending`, detecta
  alteração de colunas imutáveis, resolve `approved`/`corrected` e cria o split
  agrupado somente depois da abertura do gate humano.
- **Concluído — piloto técnico de seis casos:** GPT A, GPT B, Qwen inicial e
  Qwen revisor foram executados; cinco linhas foram aprovadas, uma corrigida
  humanamente e o Notebook 4 abriu o gate com hashes válidos e sem leakage de
  `links_post`. Essa cobertura continua insuficiente para treino estruturado.
- **Decisão de escala adotada:** executar `pilot_080`, com 80 casos
  balanceados e provenientes apenas de `train` e `calibration`. A rodada usa
  diretórios versionados para preservar os seis casos anteriores.
- **Dependência externa atual:** concluir as 240 anotações independentes da
  rodada ampliada, revisar manualmente o novo XLSX e decidir se a cobertura
  deve avançar para centenas ou milhares de exemplos.
- **Não iniciado:** SFT, DPO, RLVR/GRPO, avaliação final e release do modelo.

## Componentes reaproveitáveis

- `src/classify.py`: `ClassifierBackend`, adapters OpenAI/Ollama/Hugging Face,
  `build_classifier` e `run_classification`.
- `src/schemas.py`: contrato `ptbr-offensive-structured-v1` com enums e campos
  usados pelos três backends.
- `src/verifiers.py`: validação de schema, evidence literal e coerências.
- `src/evaluate.py`: Macro-F1, precisão, recall e F1 por classe.
- `src/review.py`: validação das três rotas, anonimização, acordo por campo e
  preparação do pacote para decisão humana.
- `src/review_workbook.py`: contrato XLSX, hashes por linha, proteção e campos
  humanos.
- `src/curation.py`: validação do retorno humano, materialização do gold e split
  agrupado por `links_post`.
- `notebooks/verifiable_safety_guardrails.example.ipynb`: scaffold de execução
  end-to-end.
- `outputs/sheet-output/plano-experimental-guardrails.xlsx`: matriz
  experimental inicial.

## Contrato transversal de linhagem

No piloto de anotação e revisão:

```text
id | text | gold_label | source_sha256
annotator_id | provider | model | prompt_version | schema_version
raw_response | structured_fields | verification_flags | error
gpt_agreement_* | conflicting_fields | candidate_order | candidate_a_* | candidate_b_*
qwen_initial_*  # diagnóstico e proveniência; não decide o gold
human_review_status | human_ok | human_selected_candidate | human_* | human_notes
```

A partir do Notebook 4, quando o split experimental existir:

```text
id | group_id | split | split_version | dataset_version
condition_id | run_id | seed | model | checkpoint | error_type
```

Textos brutos e respostas potencialmente sensíveis permanecem em `outputs/`,
fora do Git. Nenhuma falha é descartada silenciosamente. Dataset label,
decisão do modelo, fonte da anotação e versões permanecem separados.

## Resultado ao concluir o fluxo

Ao terminar o Notebook 3, teremos propostas independentes, conformidade por
modelo, acordo entre GPTs, candidatos A/B anônimos e um XLSX pronto para
decisão humana. Ao terminar o Notebook 4, teremos o gold estruturado escolhido
ou sintetizado pelo humano, a cobertura alcançada registrada e um split
agrupado definitivo para os experimentos. Os Notebooks 5 e 6 continuam
responsáveis pelo pós-treinamento, avaliação e release.

---

# Notebook 1 — Exploração inicial da HateBR

**Arquivo atual:** `notebooks/entrega_1_auditoria_hatebr.ipynb`

**Papel:** conhecer e validar a fonte local e produzir um split simples apenas
como diagnóstico reproduzível. Esta etapa não congela o protocolo experimental.

## Entradas

- `data/HateBR.csv`, com `id`, `comentario`, três votos, `label_final`,
  `links_post` e `account_post`.
- Proporções 80/10/10 e seed 42.

## O que já existe

- 7.000 exemplos; `label_final` balanceado em 3.500/3.500.
- 5.684 casos com concordância 3/3 e 1.316 com voto 2×1.
- `label_final` coincide com a maioria dos votos em todas as linhas do snapshot.
- Não foram detectados IDs ou textos vazios nem duplicatas exatas.
- O notebook foi executado com agregados seguros e sem expor textos, URLs ou
  contas.

## Sequência de células

1. Carregar a fonte local e validar colunas e campos obrigatórios.
2. Medir ausências, IDs e duplicatas exatas.
3. Medir distribuição do label, dos votos e da concordância humana.
4. Medir comprimento e quantidade agregada de posts e contas.
5. Criar em memória o split estratificado 80/10/10 por ID.
6. Validar cobertura, balanceamento e reprodutibilidade.

## Decisões

- O split considera IDs e aceita temporariamente que `links_post` atravesse
  conjuntos.
- Os DataFrames permanecem em memória.
- Esta etapa não cria manifesto nem gold estruturado.
- O resultado não pode ser usado para comparar modelos finais.

## Saídas

Nenhum arquivo derivado. As tabelas e figuras permanecem no notebook.

## Gate de aceite

- Os 7.000 IDs aparecem exatamente uma vez no split em memória.
- `train`, `calibration` e `test` possuem 5.600, 700 e 700 linhas.
- Cada conjunto preserva 50% de cada classe.
- A limitação de origem compartilhada entre splits está explícita.

---

# Notebook 2 — Anotação multimodelo independente

**Arquivo atual:** `notebooks/entrega_2_schema_prompt.ipynb`

**Papel:** validar o contrato `offensive/non_offensive` e três rotas de
anotação independentes: GPT A, GPT B e Qwen inicial. É um teste de integração e
de persistência, não um benchmark nem gold estruturado.

## Entradas

- `data/HateBR.csv`.
- Schema, prompt, verificadores e backends compartilhados em `src/`.
- Smoke padrão com seis exemplos, três de cada classe.
- Rodada ampliada `pilot_080` com 80 exemplos, 40 por classe, selecionados dos
  splits congelados de `train` e `calibration` com prioridade para diversidade
  de `links_post` e sem acesso ao `test`.
- IDs exatos `OPENAI_MODEL_A`, `OPENAI_MODEL_B` e `QWEN_MODEL`.

O contrato é parametrizado por `NOTEBOOK_2_SAMPLE_SIZE` e
`ANNOTATION_RUN_ID`. A decisão atual usa `80` e `pilot_080`; o smoke de seis
linhas permanece preservado na raiz de `outputs/notebook_02/`.

## Sequência de células

1. Carregar configuração com todas as integrações desativadas por padrão.
2. Exigir dois IDs GPT distintos antes de habilitar OpenAI.
3. Preparar a mesma amostra para os três anotadores.
4. Exibir política, prompt e schema executáveis.
5. Fazer preflight independente de GPT A, GPT B e Qwen.
6. Executar os três modelos sem compartilhar respostas entre eles.
7. Preservar por linha raw response, parse, verificadores, erro e identidade do
   anotador.
8. Nas rodadas ampliadas, registrar o split de origem e impedir qualquer linha
   de `test`.
9. Comparar diagnósticos de integração e revisão sem tratar 80 casos como
   cobertura suficiente para treino estruturado.

## Contrato de anotação

`label_final` é convertido em `gold_label` e entregue como restrição imutável.
Os modelos propõem a estrutura explicativa e devem repetir o gold em
`decision`. Divergência é registrada por `decision_matches_gold=false`.

```yaml
OffensiveLanguageAnalysis:
  target: string
  target_type: protected_group | individual | other | none
  attack: dehumanization | insult | threat | exclusion | stereotype | other | none
  evidence: string
  context: direct_attack | reported_speech | counterspeech | quotation | ambiguous | other
  decision: offensive | non_offensive  # deve repetir gold_label
```

## Saídas

```text
outputs/notebook_02/
├── hatebr_annotation_sample.csv
├── gpt_a_annotations.csv
├── gpt_b_annotations.csv
├── qwen_initial_annotations.csv
└── annotation_run_manifest.json

outputs/notebook_02/pilot_080/
└── os mesmos cinco artefatos, sem sobrescrever o smoke anterior
```

## Gate de aceite

- Schema e prompts possuem versões explícitas.
- Os dois IDs GPT são diferentes e ficam registrados no manifesto.
- As três integrações começam desativadas e podem ser habilitadas separadamente.
- Os três anotadores recebem exatamente os mesmos IDs, textos e gold binário.
- Nenhuma resposta de modelo entra no prompt de outro modelo nesta etapa.
- Respostas inválidas e falhas não interrompem o lote.

---

# Notebook 3 — Conformidade e pacote XLSX para decisão humana

**Arquivo:** `notebooks/entrega_3_pacote_revisao_piloto.ipynb`

**Papel:** validar as três propostas independentes, medir acordo entre GPT A e
GPT B, apresentar os candidatos GPT de forma anônima e gerar um XLSX pronto
para seleção ou síntese humana. A saída ainda não é gold.

## Entradas

- `outputs/notebook_02/gpt_a_annotations.csv`.
- `outputs/notebook_02/gpt_b_annotations.csv`.
- `outputs/notebook_02/qwen_initial_annotations.csv`.
- `data/HateBR.csv`, usada para validar IDs e registrar o hash da fonte.
- `SCHEMA_VERSION`, prompt de anotação e verificadores versionados.

## Sequência de células

1. Validar cobertura, unicidade, texto, gold, schema e modelos dos três CSVs.
2. Recalcular os verificadores determinísticos para cada resposta.
3. Calcular acordo GPT A/B por campo; conflito permanece `unresolved`.
4. Criar Candidato A/B sem identidade de modelo e alternar a ordem de forma
   determinística pelo ID.
5. Achatar os campos dos candidatos e suas verificações para inspeção humana.
6. Manter o Qwen inicial somente como diagnóstico e proveniência imutável.
7. Gerar o pacote tabular e o XLSX de revisão humana `human-review-v3`.
8. Reler o XLSX e verificar abas, colunas, validações e status inicial.

## Regras

- Igualdade categórica é exata; `target` recebe somente normalização de espaços
  para o indicador de acordo; `evidence` permanece literal.
- Dois GPTs produzem acordo ou conflito, nunca maioria.
- Candidato A/B é a apresentação de revisão; a origem real permanece apenas na
  proveniência imutável.
- O Qwen inicial não é mostrado como recomendação nem usado para resolver o
  gold.
- Erro ou falha formal em GPT A/B, além de conflito entre eles, marca a linha
  para atenção humana.
- `approved` exige a escolha humana de `candidate_a` ou `candidate_b`.
- `corrected` exige `human_synthesis` e o preenchimento dos campos `human_*`.

## Contrato mínimo do XLSX

```text
id | text | gold_label | source_sha256 | schema_version
gpt_a_* | gpt_b_* | qwen_initial_*
gpt_agreement_* | conflicting_fields | candidate_a_source | candidate_b_source
candidate_a_* | candidate_b_* | needs_human_attention
human_review_status | human_ok | human_selected_candidate
human_target | human_target_type | human_attack | human_context | human_evidence
human_notes
```

Somente as colunas humanas são editáveis. `human_review_status` aceita
`pending`, `approved`, `corrected` ou `rejected`;
`human_selected_candidate` aceita `candidate_a`, `candidate_b`,
`human_synthesis` ou `none`; `human_ok` fica vazio enquanto pendente e recebe
`TRUE`/`FALSE` após decisão.

## Saídas

```text
outputs/notebook_03/
├── annotation_review_package_v3.csv
├── human_review_pilot_v3.xlsx
└── review_package_manifest.json

outputs/notebook_03/pilot_080/
└── os mesmos três artefatos da rodada ampliada
```

## Gate de aceite

- Uma linha por ID comum aos três anotadores.
- Texto, gold, hash, versões e respostas permanecem rastreáveis.
- Candidatos A/B aparecem em primeiro plano sem identidade de modelo.
- Nenhuma chamada de modelo ocorre no Notebook 3.
- O XLSX contém `Review`, `Instructions`, `Summary` e `Provenance`.
- Todas as linhas começam com `human_review_status=pending` e `human_ok` vazio.
- O arquivo reabre sem perder linhas, colunas, validações ou proteção das
  colunas imutáveis.

---

# Gate externo — Validação humana piloto e decisão de escala

Esta dependência ocorre entre os Notebooks 3 e 4. O piloto valida taxonomia,
revisão assistida e ergonomia antes de qualquer compromisso com 7.000 linhas.

## Entrada

`outputs/notebook_03/<run_id>/human_review_pilot_v3.xlsx`

## Procedimento

1. Revisar todas as linhas da aba `Review` sem alterar colunas imutáveis.
2. Usar `approved`, `human_ok=TRUE` e escolher `candidate_a` ou `candidate_b`
   quando um candidato estiver integralmente correto.
3. Usar `corrected`, `human_ok=FALSE`, escolher `human_synthesis` e preencher
   os campos `human_*` quando nenhum candidato estiver integralmente correto.
4. Usar `rejected`, `human_ok=FALSE` e escolher `none` quando a linha não puder
   ser resolvida sob a política atual.
5. Registrar notas somente quando necessárias para explicar decisão ou dúvida.
6. Salvar o XLSX e decidir se a cobertura deve ser ampliada.

## Gate de conclusão

- Exatamente os IDs do pacote piloto, sem duplicatas.
- Nenhuma linha permanece `pending`.
- `approved` implica `human_ok=TRUE`, seleção de A/B e campos `human_*` vazios.
- `corrected` implica `human_ok=FALSE`, `human_synthesis` e campos `human_*`
  coerentes com o schema.
- `rejected` implica `human_ok=FALSE`, seleção `none` e não cria gold
  estruturado.
- Colunas imutáveis e hashes permanecem preservados.

---

# Notebook 4 — Validação humana, gold e split experimental

**Arquivo:** `notebooks/entrega_4_consolidacao_gold.ipynb`

**Papel:** tratar o XLSX humano como entrada externa não confiável, validar sua
integridade, materializar somente o gold estruturado aprovado/corrigido e criar
o split experimental definitivo agrupado por `links_post`.

## Entrada obrigatória

```text
outputs/notebook_03/<run_id>/human_review_pilot_v3.xlsx
outputs/notebook_03/<run_id>/review_package_manifest.json
```

Um arquivo de maior cobertura pode substituir o piloto apenas após decisão de
escala. Linhas ausentes nunca são completadas com resultados dos modelos.

## Sequência de células

1. Ler a HateBR, o manifesto e a aba `Review` do XLSX.
2. Validar colunas, tipos, unicidade e conjunto exato de IDs.
3. Recalcular hashes e detectar alterações nas colunas imutáveis.
4. Exigir decisão humana completa e coerente com `human_ok`.
5. Resolver campos finais: `approved` usa o candidato A/B explicitamente
   selecionado; `corrected` usa `human_*`; `rejected` permanece sem gold.
6. Validar schema, enums, coerências e `evidence` literal nos campos finais.
7. Criar o gold estruturado apenas para linhas aprovadas ou corrigidas.
8. Definir grupos a partir de `links_post` para toda a HateBR.
9. Criar o split agrupado apenas se ele ainda não existir; rodadas posteriores
   validam e reutilizam o manifesto congelado.
10. Materializar datasets e manifestos com a cobertura humana real.

```text
approved + candidate_a/b       → candidato selecionado → final_*
corrected + human_synthesis    → human_*               → final_*
rejected + none                → sem gold estruturado
annotation_source = human_decision
split_version = links_post_grouped_v1
```

## Saídas

```text
outputs/notebook_04/
├── human_review_validated.csv
├── structured_gold_reviewed_v3.csv
├── split_assignments_links_post_v1.csv
├── train_binary_v1.csv
├── calibration_binary_v1.csv
├── test_binary_v1.csv
├── structured_splits/
├── human_review_validation.json
├── curation_report.json
├── dataset_manifest_v1.json
└── review_return_required.csv  # somente se houver erro

outputs/notebook_04/<run_id>/
├── human_review_validated.csv
├── structured_gold_reviewed_v3.csv
├── human_review_validation.json
└── dataset_manifest_v1.json  # referencia o split congelado na raiz
```

## Gate de aceite

- IDs e colunas imutáveis reconciliam com o pacote candidato.
- Nenhuma linha permanece pendente ou possui decisão humana incoerente.
- Toda linha aprovada/corrigida forma um objeto válido e com evidence literal.
- Linhas rejeitadas não entram silenciosamente no gold estruturado.
- Nenhum `links_post` aparece em mais de um split.
- Os três splits binários recompõem as 7.000 linhas.
- O manifesto registra a cobertura real do gold estruturado.

## Decisões

- O label binário continua vindo de `label_final`.
- Os campos estruturados vêm exclusivamente da resolução humana do XLSX.
- GPTs permanecem como candidatos; Qwen inicial permanece somente como
  diagnóstico e proveniência, nunca como fonte final.
- O split agrupado só é criado nesta etapa e permanece imutável depois dela.
- `test` fica bloqueado; somente `train` e `calibration` orientam o Notebook 5.
- Condições estruturadas permanecem bloqueadas se a cobertura humana for
  insuficiente.

---

# Notebook 5 — Baselines e pós-treinamento de modelos abertos

**Nome sugerido:** `05_pos_treinamento_modelos_abertos.ipynb`

**Papel:** medir o ponto de partida e produzir checkpoints especializados
usando apenas modelos abertos. Qwen é a família inicial, mas os contratos
permitem outros modelos abertos.

## Entradas

- `train_binary_v1.csv`, `calibration_binary_v1.csv` e o manifesto do split.
- Splits estruturados do Notebook 4, quando houver cobertura humana suficiente
  para a condição correspondente.
- Política, schema e manifesto do dataset.
- Checkpoint aberto treinável e configuração de hardware.

## O que já existe

- Inferência estruturada com Qwen 2.5 3B via Ollama em smoke tests.
- Pipeline de batch, preservação de raw output, parse e verificadores.
- Ambiente de treino validado na VM compartilhada `uff-delta` com uma RTX 3050
  de 8 GiB e Qwen 2.5 0.5B quantizado em 4 bits.
- Smokes isolados de SFT e DPO já confirmaram treino, persistência e recarga de
  adapters, mas ainda não constituem as condições comparáveis deste notebook.

## Matriz de condições

```text
OPEN_BASE_DIRECT            classificação direta do checkpoint base
OPEN_BASE_STRUCTURED        checkpoint base com saída estruturada
OPEN_SFT_BINARY             SFT para decisão binária
OPEN_SFT_STRUCTURED         SFT para decisão e campos estruturados
OPEN_DPO_BINARY             DPO para comportamento binário
OPEN_DPO_STRUCTURED         DPO para saída estruturada
OPEN_RLVR_GRPO_STRUCTURED   RL com reward verificável e GRPO
```

As condições formam uma progressão científica e gravam artefatos
independentes. O DPO científico só começa após a definição e o registro da
estratégia de `chosen/rejected`.

### Refinamento do primeiro piloto

A matriz científica acima permanece inalterada. Para o primeiro piloto com
`Qwen/Qwen2.5-0.5B-Instruct`, o Notebook 5 adota um fluxo híbrido: o treino e a
inferência ocorrem fora do notebook, por um único runner, enquanto o notebook
valida entradas, importa artefatos e produz a análise comparável.

Condições executáveis neste piloto:

```text
OPEN_BASE_DIRECT
OPEN_BASE_STRUCTURED
OPEN_SFT_BINARY
OPEN_DPO_BINARY_LABEL_FLIP_ABLATION
```

`OPEN_DPO_BINARY_LABEL_FLIP_ABLATION` é uma condição auxiliar, não substitui
`OPEN_DPO_BINARY` na matriz científica e nunca é elegível para release. Seus
pares são sintéticos: a resposta correta é `chosen` e o label invertido é
`rejected`. As condições `OPEN_SFT_STRUCTURED`, `OPEN_DPO_BINARY` científico,
`OPEN_DPO_STRUCTURED` e `OPEN_RLVR_GRPO_STRUCTURED` permanecem bloqueadas.

`OPEN_BASE_STRUCTURED` é mantida porque permite medir a decisão binária e a
validade formal sobre toda a calibração. Com apenas seis linhas de gold
estruturado revisado, conformidade de schema e verificadores não deve ser
apresentada como correção semântica dos campos.

## Execução híbrida do piloto

O runner externo oferece somente três operações:

```text
sft-binary
dpo-label-flip
predict --mode direct|structured
```

O notebook não treina, não abre SSH e não carrega `test`. Ele apenas exibe os
comandos reproduzíveis, importa os resultados gerados na VM e analisa
`calibration`. Para a VM são transferidos somente código, lock, `train` e
`calibration`.

Configuração congelada do piloto:

- `run_id=qwen25_05b_seed42_v1`, seed 42 e modelo
  `Qwen/Qwen2.5-0.5B-Instruct`;
- QLoRA NF4 com BF16, `target_modules="all-linear"`, LoRA `r=8`,
  `alpha=16` e `dropout=0,05`;
- sequência 512, batch 1 e acumulação de gradiente 8;
- SFT por uma época, LR `2e-4`, dataset `prompt/completion` e loss somente na
  resposta (`completion_only_loss=True`);
- DPO por uma época, LR `1e-5`, beta `0,1`, iniciado do adapter SFT, com
  referência congelada e log-probs da referência pré-computados;
- todas as 5.326 linhas de `train`; `calibration` nunca participa do gradiente;
- inferência determinística: resposta direta estrita
  `offensive|non_offensive` ou schema estruturado e verificadores existentes.

## Sequência de células

1. Validar hashes, contagens, labels e ausência de leakage.
2. Mostrar o perfil agregado de `train` e `calibration`.
3. Registrar condições prontas e bloqueadas.
4. Exibir os comandos de execução externa, sem executá-los.
5. Importar e validar adapters, configurações e predições.
6. Exigir exatamente os mesmos 863 IDs em todas as condições concluídas.
7. Calcular Macro-F1, accuracy, métricas por classe, matriz de confusão,
   falhas, validade do label e latência.
8. Para `OPEN_BASE_STRUCTURED`, calcular schema e verificadores separadamente,
   sem tratá-los como correção semântica.
9. Mostrar comparação pareada simples: erros corrigidos e introduzidos.
10. Gerar `condition_registry.json` e `stage_index.csv`.

## Contrato comum de predições

```text
example_id | split | gold_label | condition_id | run_id | seed
model | base_checkpoint | trained_checkpoint | output_mode
raw_response | parsed_decision | structured_fields | valid_schema
verification_flags | latency_ms | error_type
```

## Runner externo

O piloto usa um único módulo `src/post_training.py`. Generalizações para
treino estruturado, DPO científico e GRPO ficam adiadas até seus respectivos
gates serem satisfeitos.

## Saídas

```text
outputs/notebook_05/
├── condition_registry.json
├── runs/<condition_id>/<run_id>/
│   ├── config.json
│   ├── training_metrics.json
│   ├── predictions_calibration.csv
│   ├── metrics_calibration.json
│   ├── logs/
│   ├── checkpoint_or_adapter/
│   └── preference_manifest.json  # apenas na ablação DPO
└── stage_index.csv
```

Antes do Notebook 6, uma decisão humana cria
`selection_for_notebook_06.json` com condição, run, justificativa e confirmação
de que somente `calibration` foi consultado. O Notebook 5 não seleciona nem
promove automaticamente um candidato. O modelo 0.5B pode ser candidato, mas a
ablação DPO sintética permanece inelegível.

## Gate de aceite

- Cada condição concluída tem configuração, linhagem, checkpoint e predições.
- Antes da rodada completa, um smoke estratificado de 32 linhas confirma a
  recarga dos adapters e o contrato das predições.
- A comparação em `calibration` usa os mesmos 863 IDs.
- Falhas permanecem no denominador e matrizes reconciliam com as métricas.
- Nenhum fluxo do Notebook 5 acessa `test`.
- A ablação DPO sintética aparece explicitamente como ablação inelegível.
- Métricas semânticas e formais permanecem separadas.
- A análise é reproduzível ao reabrir o notebook com kernel limpo.
- Condições bloqueadas aparecem sem resultados estimados.

## Decisões

- Nenhum GPT proprietário participa desta etapa.
- A configuração é escolhida em `calibration`; `test` não é consultado.
- Todas as condições preservam o mesmo contrato de saída.
- Falhas e outputs inválidos permanecem no denominador.
- Métricas binárias e formais permanecem separadas.
- RLVR/GRPO só começa com reward e testes de sanidade documentados.
- SFT usa o formato `prompt/completion` com loss somente na resposta.
- QLoRA quantizado usa `target_modules="all-linear"`.

```text
train → runner externo (SFT + ablação DPO)
calibration → inferência externa → Notebook 5 (validação + análise)
            → decisão humana → candidato pré-registrado para o Notebook 6
```

---

# Notebook 6 — Avaliação final, análise de erros e release

**Nome sugerido:** `06_avaliacao_final_e_release.ipynb`

**Papel:** executar a avaliação final no test congelado, comparar os modelos
abertos, selecionar o artefato e publicar um pacote reproduzível.

## Entradas

- `test_binary_v1.csv`, os campos estruturados disponíveis e
  `dataset_manifest_v1.json`.
- `stage_index.csv`, checkpoints/adapters e manifests do Notebook 5.
- Configuração selecionada previamente em `calibration`.

## Sequência de células

1. Validar comparabilidade de IDs, hashes, política, schema e versões.
2. Executar baseline e candidatos abertos pré-registrados no test.
3. Calcular métricas binárias, estruturadas e formais separadamente.
4. Gerar matriz de confusão, intervalos pareados e deltas por exemplo.
5. Analisar erros por classe, concordância humana, comprimento e tipo de falha.
6. Selecionar o artefato com regra explícita e registrar trade-offs.
7. Exportar checkpoint/adapters, formato de inferência, model card e manifesto.

## Métricas

Semânticas:

- Macro-F1 como métrica primária da decisão.
- Precisão, recall e F1 por classe, accuracy e matriz de confusão.
- Métricas contra gold humano para os campos estruturados.
- Intervalos por bootstrap pareado quando aplicável.

Formais e operacionais:

- `valid_label_rate`, `valid_schema_rate`, `all_constraints_pass_rate`.
- `evidence_in_text_rate` e coerências condicionais.
- Taxas de parse e geração, latência p50/p95 e memória.

Conformidade formal nunca é apresentada como correção semântica.

## Funções externas

```python
load_release_candidates(stage_index) -> Mapping[str, RunArtifacts]
validate_test_comparability(candidates, test, manifest) -> ComparisonValidation
run_final_test(candidate, test, config) -> pd.DataFrame
evaluate_binary_decision(gold, pred) -> BinaryMetrics
evaluate_structured_fields(gold, pred, policy) -> StructuredMetrics
evaluate_formal_constraints(predictions) -> FormalMetrics
analyze_paired_errors(runs, gold) -> ErrorAnalysis
package_open_model(candidate, evaluation, config) -> ReleaseArtifacts
```

Módulos sugeridos: `src/comparison.py`, `src/structured_evaluation.py` e
`src/release.py`.

## Saídas

```text
outputs/notebook_06/
├── comparison_matrix.csv
├── metrics_by_condition.json
├── confusion_matrices/
├── paired_deltas.csv
├── error_slices.csv
├── figures/
├── final_evaluation_report.md
└── release/
    ├── model_or_adapter/
    ├── model_card.md
    ├── inference_config.json
    ├── evaluation_summary.json
    └── release_manifest.json
```

## Gate de aceite

- Todas as condições usam exatamente os mesmos IDs do test.
- Métricas semânticas, estruturadas, formais e operacionais estão separadas.
- Matrizes de confusão reconciliam com `n_test` e as falhas.
- O artefato selecionado reproduz a inferência documentada.
- Model card e release manifest registram dados, política, limitações, riscos e
  resultados.

## Decisões

- Somente modelos abertos são executados nesta etapa.
- O test é usado uma vez na comparação final pré-registrada.
- Nenhuma linha inválida é removida para melhorar métricas.
- Cada número da matriz aponta para predições, manifesto e checkpoint.
- A seleção explicita trade-offs e não soma métricas incompatíveis.

```text
test congelado + candidatos abertos → inferência comparável
        → métricas + erros + trade-offs → seleção
        → checkpoint/model card/config/manifest de release
```

## Referências

- [Apresentação metodológica](https://docs.google.com/presentation/d/1iEj4IIZqJNUzEaAlOMhZL4o4UNKnRz9T1pfNuJoMcSc/edit)
- `docs/estudo-orientado/`
- `docs/guia-guard-post-treinamento/`
- `data/HateBR.csv`
