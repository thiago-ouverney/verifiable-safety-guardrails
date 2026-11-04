# Entrega 1 — exploração simples da HateBR

> **Estado:** concluída; implementação, execução e resultados concentrados em
> `notebooks/entrega_1_auditoria_hatebr.ipynb`.

## Objetivo e resultado esperado

Usar diretamente `data/HateBR.csv` para conhecer a composição da base e criar,
em memória, uma divisão estratificada e reprodutível para a tarefa binária
`offensive/non_offensive`.

Ao final, o notebook deve:

- validar o schema mínimo e a integridade dos 7.000 IDs;
- preservar as colunas originais e acrescentar `gold_label`, com
  `0 → non_offensive` e `1 → offensive`;
- apresentar resumos agregados de qualidade, classes, votos, comprimentos,
  posts e contas;
- identificar extremos somente por ID, classe e comprimento;
- criar `train`, `calibration` e `test` em memória, na proporção 80/10/10;
- executar sem chamadas a modelos ou serviços externos.

As tabelas, verificações e figuras exibidas no notebook são o registro do run.
Esta entrega não cria perfil, manifesto nem cópias físicas dos splits.

## Desenho adotado

- **Fonte local:** `data/HateBR.csv`.
- **Unidade de divisão:** cada ID, sem agrupamento por `links_post`.
- **Método:** ordenar por `id`; separar 80%/20% com
  `train_test_split(..., stratify=..., random_state=42)`; dividir os 20%
  restantes igualmente com uma segunda chamada estratificada e a mesma seed.
- **Resultado esperado:** 5.600 IDs em `train`, 700 em `calibration` e 700 em
  `test`, com equilíbrio 50/50 entre as classes em cada conjunto.
- **Persistência:** nenhuma; os dataframes e a tabela `id`, `gold_label`,
  `split` existem apenas durante a execução do notebook.

## Decisão metodológica e limitação

O split é deliberadamente simples e feito por ID. Não há agrupamento por URL,
post, conta ou texto duplicado. Portanto, exemplos associados ao mesmo
`links_post` podem aparecer em conjuntos distintos. Esse risco de leakage é
conhecido e aceito para esta primeira versão pontual; uma divisão agrupada pode
ser avaliada em uma etapa futura, sem ser antecipada neste notebook.

## Escopo

### Incluído

- carregamento e validações mínimas da fonte local;
- exploração agregada, sem expor comentários, URLs ou contas;
- criação e validação do split em memória;
- registro da decisão e da limitação metodológica.

### Excluído

- download, fixação de commit, hash ou verificação de licença da fonte;
- política operacional, revisão manual e classificação com LLM;
- agrupamento anti-leakage, `GroupKFold` ou normalização de duplicatas;
- dataclasses, contratos auxiliares ou módulo de dados dedicado;
- persistência de `dataset_profile`, manifesto ou datasets derivados;
- treinamento, inferência e avaliação de modelos.

## Critérios de aceite

1. O notebook executa todas as células em ordem, usando somente a fonte local.
2. Há 7.000 IDs únicos, sem texto vazio, e os campos de votos e
   `label_final` contêm somente os valores esperados.
3. Cada ID aparece exatamente uma vez no resumo dos splits.
4. Os tamanhos são 5.600/700/700 e todas as partições permanecem balanceadas.
5. Repetir o bloco com seed 42 devolve os mesmos IDs em cada partição.
6. Nenhum output expõe comentários, URLs ou nomes de contas.
7. Nenhum arquivo derivado é escrito em `outputs/` ou em outro diretório.

Consulte o [runbook](runbook.md), a [nota de decisões](decisions.md), o
[log da sessão](session-log.md) e o [relatório final](relatorio-final.md).
