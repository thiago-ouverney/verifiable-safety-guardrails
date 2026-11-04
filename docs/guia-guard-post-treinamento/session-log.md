# Registro de sessões — guard model pós-treinado

## 2026-10-07 America/Sao_Paulo — Construção do guia pedagógico

- **Pedido:** explicar progressivamente como anotação humana, SFT, avaliação e
  DPO se conectam; registrar o entendimento em documento Markdown após
  validação do roteiro.
- **Entendimento consolidado:** o objeto inicial é o guard `G`, que recebe um
  texto e devolve decisão/estrutura. Um modelo gerador `X` é distinto e não é
  treinado diretamente pela base de comentários.
- **Dados discutidos:** rótulos binários humanos permitem SFT binário;
  estrutura gerada por LLM é silver até validação humana. Gold estruturado
  precisa registrar quais campos foram efetivamente revisados.
- **Avaliação discutida:** splits separados em treino, validação e teste;
  Macro-F1 da decisão compara todas as condições. Campos estruturados e
  verificadores acrescentam métricas, mas não substituem correção semântica.
- **Pós-treinamento discutido:** SFT cria `G_SFT`; DPO pode refiná-lo com pares
  `chosen/rejected`, humanos ou sintéticos controlados. DPO e RLVR permanecem
  condicionais aos resultados de SFT e aos gates de dados.
- **Decisões adotadas:** nenhuma decisão de escopo ou de execução foi adotada
  nesta sessão.
- **Documentos criados:** `README.md`, `runbook.md`, `session-log.md` e
  `decisions.md` nesta pasta; link adicionado a `docs/README.md`.
- **Próxima ação e responsável:** usuário valida a formulação do escopo;
  depois, Codex registra a decisão e conduz a sessão de política/taxonomia.
- **Status:** aguardando decisão de escopo.

## 2026-10-07 America/Sao_Paulo — Objetivo comparativo e RLVR

- **Entendimento consolidado:** o estudo compara condições isoladas e
  sequenciais de pós-treinamento para o guard `G`, sempre no mesmo teste gold
  independente.
- **Esclarecimento:** RLVR/GRPO híbrido é a condição mais avançada prevista,
  não uma obrigação. Ele só é executado se SFT e DPO não responderem à hipótese
  com menor custo e se a recompensa passar os gates metodológicos.
- **Correção terminológica:** a política pode ter decisão binária; a comparação
  é entre supervisão/saída binária e supervisão/saída estruturada.
- **Documentos alterados:** `README.md` deste guia.
- **Status:** entendimento pedagógico aceito; escopo da decisão da política
  continua pendente.

## 2026-10-07 America/Sao_Paulo — Funcionamento de RLVR/GRPO

- **Entendimento consolidado:** RLVR atualiza o guard a partir de múltiplas
  análises geradas para o mesmo texto e pontuadas por uma recompensa híbrida;
  GRPO compara essas respostas dentro do grupo.
- **Separação preservada:** verificadores medem propriedades formais; gold
  humano fornece o sinal semântico. Nenhum dos dois substitui o outro.
- **Gate registrado:** a recompensa deve ser calibrada fora do teste e resistir
  a atalhos antes de qualquer execução de RLVR.
- **Documentos alterados:** `README.md` deste guia.
