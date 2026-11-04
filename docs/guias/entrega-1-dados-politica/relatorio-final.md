# Relatório final — Notebook 1: exploração simples da HateBR

> **Estado:** concluído; as nove células de código foram executadas e os
> resultados agregados seguros foram preservados no próprio notebook.

## Resumo executivo

O Notebook 1 foi redesenhado como uma exploração local, linear e pontual da
HateBR. Ele usa `data/HateBR.csv`, deriva a tarefa binária
`offensive/non_offensive`, apresenta somente resumos seguros e cria em memória
um split estratificado 80/10/10 com seed 42.

O notebook não consulta fontes externas, não chama modelos e não materializa
perfil, manifesto ou datasets derivados. Os resultados do run permanecem nas
próprias células.

## Objetivo e escopo executado

- validar schema, IDs, textos, votos e rótulo final;
- preservar as colunas originais e acrescentar `gold_label`;
- inspecionar dimensões, tipos, ausências, duplicatas e classes;
- resumir concordância dos votos, comprimentos, posts e contas;
- visualizar comprimentos e extremos sem expor textos, URLs ou contas;
- criar e validar `train`, `calibration` e `test` somente em memória.

Política operacional, revisão manual, LLMs, treinamento e avaliação de modelos
não fazem parte desta entrega.

## Dados e rótulo

- **Fonte usada:** `data/HateBR.csv`, já disponível localmente.
- **Campo de origem:** `label_final`.
- **Mapa canônico:** `0 → non_offensive`; `1 → offensive`.
- **Unidade:** ID individual.

Não foi realizada fixação adicional de commit, SHA-256 ou licença, conforme a
simplificação explicitamente adotada para este trabalho pontual.

## Split e decisão metodológica

Após ordenar a entrada por `id`, o notebook usa duas chamadas estratificadas de
`train_test_split` com `random_state=42`: a primeira separa 80% para treino e
20% para uma partição temporária; a segunda divide essa partição em calibração
e teste de mesmo tamanho.

Não há agrupamento por `links_post`, conta ou texto duplicado. Exemplos ligados
ao mesmo post podem atravessar partições, portanto há risco conhecido de
leakage. Esse risco foi aceito para a primeira versão e está registrado em
[decisions.md](decisions.md).

## Evidências de aceite

O registro autoritativo da execução é
`notebooks/entrega_1_auditoria_hatebr.ipynb`. A execução final confirmou:

- 9 de 9 células de código executadas, com 12 outputs e nenhum erro;
- 7.000 IDs únicos, distribuídos uma única vez;
- 5.600 itens em `train`, 700 em `calibration` e 700 em `test`;
- 2.800 itens de cada classe no treino e 350 de cada classe nas demais
  partições;
- atribuições idênticas ao repetir o procedimento com seed 42;
- nenhum valor bruto de `comentario`, `links_post` ou `account_post` nos
  outputs inspecionados antes do salvamento; os nomes dos campos aparecem
  somente em resumos de schema e ausências.

## Saídas e limitações

As tabelas, figuras e verificações agregadas ficaram somente no notebook. Não
foram criados `dataset_profile.json`, manifestos, CSVs de split ou arquivos em
`outputs/`.

A principal limitação é o split por ID sem proteção contra leakage por post.
Antes de usar estas partições para uma comparação definitiva de modelos, deve-se
reavaliar se o desenho experimental exige agrupamento e materialização
controlada dos datasets.
