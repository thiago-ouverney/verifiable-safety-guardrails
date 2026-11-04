# Decisões metodológicas

Este diretório registra apenas decisões **adotadas** que alteram política,
taxonomia, dados, matriz experimental ou interpretação de resultados. Propostas
e debates permanecem no estudo orientado até serem aprovados.

## Convenção

Use `NNNN-slug.md` e inclua: contexto, decisão, alternativas consideradas,
consequências, data e referências afetadas. Ao substituir uma decisão, mantenha
o registro anterior e marque-o como substituído.

## Decisões adotadas

- [0001 — escopo e split simples do Notebook 1](0001-notebook-1-hatebr-split-simples.md):
  adota `offensive/non_offensive` como tarefa principal e define o split
  exploratório em memória, sem agrupamento ou artefatos persistidos.
- [0002 — contrato `offensive/non_offensive` v1](0002-contrato-offensive-v1.md):
  substitui o contrato legado e define política, evidência e smoke test da
  análise estruturada.
- [0003 — pacote piloto e split agrupado no Notebook 4](0003-pacote-piloto-e-split-agrupado-no-notebook-4.md):
  registro substituído que iniciou a revisão estruturada por um piloto com
  Qwen e um GPT.
- [0004 — anotação multimodelo, revisão Qwen e XLSX humano](0004-anotacao-multimodelo-revisao-qwen-xlsx.md):
  adota dois GPTs independentes, Qwen inicial e revisor, decisão humana
  estruturada em XLSX e ingestão validada no Notebook 4.
