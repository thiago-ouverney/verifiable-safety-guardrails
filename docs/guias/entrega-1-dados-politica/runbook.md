# Runbook — Notebook 1: exploração simples da HateBR

## Objetivo e resultado esperado

Executar `notebooks/entrega_1_auditoria_hatebr.ipynb` de ponta a ponta para
explorar `data/HateBR.csv` e validar um split estratificado 80/10/10, criado
somente em memória para a tarefa `offensive/non_offensive`.

## Pré-requisitos, segurança e custo

- executar a partir da raiz do repositório com o kernel da `.venv`;
- manter `data/HateBR.csv` no caminho esperado;
- não imprimir `comentario`, `links_post` ou `account_post`;
- não chamar APIs, modelos ou serviços externos;
- não escrever perfil, manifesto ou datasets derivados;
- interromper a execução se uma validação do notebook falhar.

Não há custo de API nem efeito em produção.

## Entradas e fluxo de execução

### 1. Abrir e executar o notebook

Abra `notebooks/entrega_1_auditoria_hatebr.ipynb` com o kernel do projeto e
execute todas as células em ordem. Não há parâmetros ou opções de liga/desliga.

O notebook deve seguir esta sequência:

1. importar pandas, Matplotlib e `train_test_split`;
2. localizar a raiz do projeto e carregar `data/HateBR.csv`;
3. validar colunas, IDs, textos, votos e `label_final`;
4. acrescentar `gold_label` sem remover os campos originais;
5. apresentar dimensões, tipos, ausências, duplicatas e classes;
6. resumir concordância dos votos, comprimentos, posts e contas;
7. exibir histograma, boxplot e extremos sanitizados;
8. ordenar por `id` e executar as duas separações estratificadas;
9. montar em memória a tabela `id`, `gold_label`, `split`;
10. validar tamanho, equilíbrio, exclusividade e reprodutibilidade dos splits.

### 2. Conferir as saídas

As saídas devem permanecer nas células do notebook e conter apenas agregados,
figuras e identificadores permitidos. Não copie resultados do run para arquivos
separados.

## Validação do resultado

A execução é aceita quando o notebook confirma:

| Verificação | Resultado esperado |
|---|---:|
| IDs únicos | 7.000 |
| `train` | 5.600 |
| `calibration` | 700 |
| `test` | 700 |
| Classes em `train` | 2.800 / 2.800 |
| Classes em `calibration` | 350 / 350 |
| Classes em `test` | 350 / 350 |
| IDs ausentes ou repetidos entre splits | 0 |
| Mudanças ao repetir com seed 42 | 0 |

Além dos valores acima, confirme que:

- as 7.000 linhas foram distribuídas exatamente uma vez;
- nenhum comentário, URL ou conta aparece nos outputs;
- nenhum arquivo de perfil, manifesto ou split foi criado;
- nenhuma chamada externa ou inferência foi realizada.

## Diagnóstico de falhas comuns

- **Arquivo ausente:** confirme que a execução parte da raiz ou de
  `notebooks/` e que `data/HateBR.csv` existe na raiz do projeto.
- **Schema divergente:** interrompa; não renomeie ou descarte campos para fazer
  a validação passar silenciosamente.
- **Contagens de split divergentes:** confirme a ordenação prévia por `id`,
  `test_size=0.20` na primeira chamada e `test_size=0.50` na segunda.
- **Classes desbalanceadas:** confirme `stratify` nas duas chamadas e o mapa de
  `label_final` para `gold_label`.
- **IDs diferentes na repetição:** confirme `random_state=42` nas duas
  chamadas e que o dataframe de entrada foi ordenado da mesma forma.
- **Output sensível:** limpe a saída afetada e substitua-a por contagens ou por
  uma tabela restrita a `id`, `gold_label` e comprimentos.

## Artefatos e metadados

- **Artefato:** `notebooks/entrega_1_auditoria_hatebr.ipynb` com os resultados
  do run nas próprias células.
- **Entrada:** `data/HateBR.csv`.
- **Tarefa:** `offensive/non_offensive`.
- **Seed:** 42.
- **Método:** duas chamadas estratificadas de `train_test_split`.
- **Limitação registrada:** ausência de agrupamento por `links_post`, com risco
  aceito de leakage entre partições.

Não há artefatos de dados persistidos nesta entrega.
