# Decisão 0001 — escopo e split simples do Notebook 1

- **Data:** 2026-11-01
- **Status:** adotada

## Contexto

A HateBR será explorada primeiro em um notebook linear e pontual. Nesta etapa,
o objetivo é conhecer a base e obter conjuntos reproduzíveis em memória, sem
antecipar a infraestrutura necessária para treinamento e avaliação de modelos.

## Decisão

A tarefa principal é `offensive/non_offensive`. O Notebook 1 usa diretamente
`data/HateBR.csv`, mapeia `label_final` 0 para `non_offensive` e 1 para
`offensive`, ordena os exemplos por `id` e aplica duas divisões estratificadas
com seed 42 para obter 80% de treino, 10% de calibração e 10% de teste.

O split considera somente os IDs. Não há agrupamento por `links_post`, e o risco
de posts relacionados atravessarem conjuntos é aceito como limitação desta
primeira versão. Os DataFrames permanecem em memória: não serão persistidos
perfil, manifesto nem CSVs de split. Arquivos físicos e resultados de modelos
ficam para etapas posteriores.

O código atual `hate/non_hate` permanece como baseline legado; esta decisão não
representa sua migração.

## Alternativas consideradas

- agrupar exemplos relacionados e persistir um manifesto já no Notebook 1;
- criar contratos e módulos reutilizáveis para perfil e validação dos splits;
- migrar o pipeline de modelos junto com a exploração dos dados.

As três alternativas foram adiadas para manter a entrega exploratória simples.

## Consequências

O notebook pode ser executado e inspecionado sequencialmente, sem novos
contratos de código ou artefatos derivados. Em contrapartida, seus splits não
devem ser tratados como protocolo definitivo de avaliação: o leakage por
`links_post` precisa ser reavaliado antes de materializar dados ou comparar
modelos.

## Referências afetadas

- `notebooks/entrega_1_auditoria_hatebr.ipynb`
- `docs/cronograma.md`
- `docs/estudo-orientado/00-estado-atual.md`
- `docs/estudo-orientado/03-dados-verificacao-e-avaliacao.md`
- `docs/estudo-orientado/04-roadmap-experimental.md`
- `docs/estudo-orientado/05-decisoes-e-proximos-passos.md`
