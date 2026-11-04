# Estudo Orientado: guardrails de segurança parcialmente verificáveis

Este estudo investiga se propriedades objetivamente verificáveis podem tornar
mais auditável o pós-treinamento de um *guard model* para discurso de ódio em
português brasileiro. A proposta não é reduzir segurança a regras mecânicas,
mas combinar sinais formais — como schema válido e evidência realmente presente
no texto — com supervisão semântica, preferências e avaliação humana. O
[README da raiz](../../README.md) descreve o software que já existe; esta pasta
organiza o problema de pesquisa, os conceitos, os dados e o plano experimental.

## Fluxo central

```text
texto PT-BR
→ saída estruturada
→ verificadores
→ reward/preferência
→ SFT, DPO ou RLVR
→ avaliação
```

Os verificadores têm dois usos que devem permanecer separados: medir uma saída
durante a avaliação e, em experimentos futuros, compor um sinal de preferência
ou recompensa. Um bom resultado no primeiro uso não demonstra que o segundo
será robusto a *reward hacking*.

## Ordem de leitura

1. [Estado atual e decisões abertas](00-estado-atual.md): o que está comprovado
   no repositório, o que ainda é proposta e os gates imediatos.
2. [10 visões do experimento](07-visoes-experimentais.md): uma leitura rápida
   do que já foi feito, do que falta e da evidência de cada frente.
3. [Problema e escopo](01-problema-e-escopo.md): motivação, hipótese, perguntas
   de pesquisa e a fronteira entre verificabilidade formal e correção semântica.
4. [Fundamentos de pós-treinamento](02-fundamentos-de-pos-treinamento.md): de SFT
   a DPO e RLVR, incluindo RLHF, PPO, divergência KL e LoRA.
5. [Dados, verificação e avaliação](03-dados-verificacao-e-avaliacao.md): estado
   empírico real, camadas de dados, sinais e métricas.
6. [Roadmap experimental](04-roadmap-experimental.md): checklist vivo,
   condições mínimas de comparação, riscos e decisões pendentes.
7. [Etapa 4 — matemática e aplicação dos métodos de pós-treinamento](06-notebook-4-matematica-e-aplicacao.md):
   guia para interpretar SFT, DPO, RLHF, RLVR/GRPO e LoRA/QLoRA no futuro
   notebook de pós-treinamento.
8. [Evidências documentais e trilha de leitura](08-evidencias-documentais-e-leituras.md):
   vídeos assistidos, bibliografia selecionada, prioridade das leituras e
   avaliação de aderência entre a proposta e a execução atual.

## Fontes de verdade

- A [proposta em PDF](<../Proposta_de_Estudo_Orientado__2026_2____Thiago_Amorim_31_08_26.pdf>)
  fixa o objetivo e o compromisso acadêmico.
- O [README da raiz](../../README.md), o código e os notebooks descrevem como o
  baseline funciona hoje.
- Esta pasta é a síntese conceitual e metodológica, atualizada quando o desenho
  do estudo mudar.
- O [portal de documentação](../README.md) orienta a execução de procedimentos;
  os [registros de experimento](../experimentos/README.md) preservam o contexto
  reproduzível de cada rodada.
- A matriz externa de leitura guarda fichamentos detalhados, resultados e notas
  de cada artigo; eles não são duplicados aqui.

Em caso de divergência, uma afirmação sobre o sistema atual deve ser conferida
no código e nos artefatos; uma afirmação sobre o objetivo do trabalho, na
proposta. O documento de [estado atual](00-estado-atual.md) e o roadmap
distinguem explicitamente o que existe do que ainda é plano.
