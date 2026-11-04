# Runbook — guard model pós-treinado

> **Executor:** misto. O usuário executa anotações, acessos a GPU e ações em
> provedores; Codex prepara documentação, scripts locais autorizados e lê
> evidências sanitizadas. Nenhuma etapa abaixo autoriza uso de credenciais,
> cloud, GPU ou mudança de dados sem aceite explícito do gate anterior.

## Plano inicial

| Fase | Entrega / gate de saída | Dependência | Trabalho ativo | Espera | Confiança | Risco principal |
|---|---|---|---:|---:|---|---|
| 0. Escopo | decisão principal da política | orientação do estudo | 20–40 min | — | média | treinar rótulo incompatível |
| 1. Política | taxonomia e guia de anotação v1 | fase 0 | 4–8 h | 1–3 dias de revisão | baixa | casos limítrofes sem regra |
| 2. Dados | dataset auditado e splits congelados | fase 1 | 2–4 h | — | média | leakage por post/contexto |
| 3. Gold | piloto multi-anotador estruturado | fases 1–2 | 6–12 h | 2–7 dias | baixa | gold parcial tratado como completo |
| 4. Baselines | B0/B1 com configuração registrada | fases 2–3 | 2–4 h | 1–6 h | média | viés de prompt e seleção no teste |
| 5. SFT | B2a/B2b avaliados no teste | fase 4 + GPU | 3–6 h | 1–8 h | baixa | comparação injusta |
| 6. DPO | B3/B4, se SFT passar o gate | fase 5 | 8–16 h | 1–2 dias | baixa | pares fracos ou atalhos |
| 7. RLVR | B5, se reward for validado | fase 6 | 12–24 h | 1–3 dias | baixa | custo sem ganho científico |

Estimativa até os resultados de SFT: 17–34 horas ativas, além da espera de
revisão/anotação e disponibilidade de GPU. DPO e RLVR não estão comprometidos;
dependem da evidência das fases anteriores.

## Gate atual — Fase 0: escopo

- **Resultado esperado:** uma decisão adotada para a classe principal e seus
  casos de fronteira.
- **Pré-requisito:** entendimento compartilhado da diferença entre o rótulo do
  dataset e a decisão da política.
- **Custo/produção:** nenhum.
- **Evidência de sucesso:** uma formulação breve da tarefa e a justificativa
  registrada em `decisions.md`.
- **Parada:** se a orientadora ou o responsável acadêmico não aprovar a
  mudança de escopo, não preparar SFT baseado nessa mudança.
- **Rollback:** não aplicável; nenhuma mutação em dados ou modelos ocorreu.
- **Status:** aguardando decisão.

## Comandos

Não há comando de implementação liberado neste gate. Após a aceitação da fase
0, cada comando de preparação de dados, treinamento ou uso de provedor deve ser
adicionado aqui com diretório, executor, risco, pré-requisito, critério de
sucesso e rollback.
