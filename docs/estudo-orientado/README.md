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

1. [Problema e escopo](01-problema-e-escopo.md): motivação, hipótese, perguntas
   de pesquisa e a fronteira entre verificabilidade formal e correção semântica.
2. [Fundamentos de pós-treinamento](02-fundamentos-de-pos-treinamento.md): de SFT
   a DPO e RLVR, incluindo RLHF, PPO, divergência KL e LoRA.
3. [Dados, verificação e avaliação](03-dados-verificacao-e-avaliacao.md): estado
   empírico real, camadas de dados, sinais e métricas.
4. [Roadmap experimental](04-roadmap-experimental.md): checklist vivo,
   condições mínimas de comparação, riscos e decisões pendentes.

## Fontes de verdade

- A [proposta em PDF](<../Proposta_de_Estudo_Orientado__2026_2____Thiago_Amorim_31_08_26.pdf>)
  fixa o objetivo e o compromisso acadêmico.
- O [README da raiz](../../README.md), o código e os notebooks descrevem como o
  baseline funciona hoje.
- Esta pasta é a síntese conceitual e metodológica, atualizada quando o desenho
  do estudo mudar.
- A matriz externa de leitura guarda fichamentos detalhados, resultados e notas
  de cada artigo; eles não são duplicados aqui.

Em caso de divergência, uma afirmação sobre o sistema atual deve ser conferida
no código e nos artefatos; uma afirmação sobre o objetivo do trabalho, na
proposta. O roadmap distingue explicitamente o que existe do que ainda é plano.
