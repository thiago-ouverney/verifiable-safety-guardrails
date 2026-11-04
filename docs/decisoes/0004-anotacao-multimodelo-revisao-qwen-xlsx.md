# Decisão 0004 — anotação multimodelo, revisão Qwen e XLSX humano

- **Data:** 2026-11-04
- **Status:** adotada
- **Substitui:** decisão 0003 no desenho dos Notebooks 2–4

## Contexto

O primeiro pacote piloto reduziu o Notebook 2 a uma proposta Qwen e uma GPT e
transformou o Notebook 3 em uma junção determinística. Esse desenho validou o
caminho técnico, mas não preservou o fluxo multimodelo desejado para produzir
propostas independentes, observar conflitos e medir como o Qwen muda depois de
receber análises de modelos proprietários.

Dois modelos GPT não formam maioria quando divergem. O Qwen também não pode ser
contado duas vezes por produzir uma resposta inicial e uma revisão. Além disso,
nenhuma dessas saídas possui autoridade para criar gold estruturado sem decisão
humana.

## Decisão

1. O Notebook 2 executa, sobre a mesma amostra, GPT A, GPT B e Qwen inicial de
   forma independente. Os IDs GPT são distintos e ficam congelados no manifesto.
2. `label_final` permanece o gold binário. Os modelos recebem `gold_label` como
   restrição e propõem os campos estruturados; `decision` deve repetir o gold.
3. O Notebook 3 recalcula verificadores, mede acordo por campo entre GPT A e GPT
   B e registra conflitos como `unresolved`.
4. O Qwen revisor recebe somente Candidato A/B anonimizados, em ordem
   determinística por ID, além do texto, gold e flags formais. Sua própria saída
   inicial não entra nesse prompt.
5. `qwen_initial` e `qwen_review` são condições do mesmo modelo. A diferença
   entre elas é registrada, mas não constitui votação adicional.
6. O Notebook 3 gera um XLSX com proveniência imutável e campos humanos
   editáveis. A decisão humana usa `pending`, `approved`, `corrected` ou
   `rejected`, acompanhada de `human_ok`, correções estruturadas e notas.
7. O Notebook 4 trata o XLSX como entrada externa não confiável. Linhas
   `approved` usam a recomendação Qwen; linhas `corrected` usam campos humanos;
   linhas `rejected` não entram no gold estruturado.
8. O split definitivo permanece no Notebook 4 e é agrupado por `links_post`
   antes de treino ou avaliação comparável.

## Alternativas consideradas

- usar igualdade GPT A/B como gold automático;
- usar Qwen inicial como terceiro voto e Qwen revisor como quarto voto;
- expor a identidade dos GPTs ao revisor;
- manter uma única coluna livre de revisão humana;
- revisar diretamente as 7.000 linhas antes de validar o piloto.

Essas alternativas foram rejeitadas por confundir acordo com correção, duplicar
o peso do Qwen, introduzir viés de identidade, dificultar ingestão estruturada
ou antecipar escala antes de validar a interface.

## Consequências

- O smoke técnico continua pequeno e não é apresentado como benchmark.
- A execução real depende de dois IDs GPT explícitos, uma rota Qwen inicial e
  uma rota Qwen revisora.
- O pacote humano preserva respostas, versões, flags e ordem dos candidatos.
- Somente aprovação ou correção humana cria gold estruturado.
- O teste final estruturado não pode usar linhas sem revisão humana concluída.
- Textos, respostas e o XLSX permanecem em `outputs/`, fora do Git.

## Referências afetadas

- `PLANO_TECNICO_NOTEBOOKS.md`
- `notebooks/entrega_2_schema_prompt.ipynb`
- `notebooks/entrega_3_pacote_revisao_piloto.ipynb`
- `notebooks/entrega_4_consolidacao_gold.ipynb`
- `src/classify.py`, `src/review.py`, `src/review_workbook.py` e `src/schemas.py`
- `docs/README.md`
- `docs/estudo-orientado/00-estado-atual.md`
- `docs/estudo-orientado/04-roadmap-experimental.md`
- `docs/estudo-orientado/05-decisoes-e-proximos-passos.md`
