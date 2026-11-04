# Decisões e propostas — guard model pós-treinado

## D-001 — Unidade inicial de pós-treinamento

- **Status:** confirmado para fins pedagógicos; já consistente com o objetivo
  vigente do estudo.
- **Decisão:** o artefato inicial a ser treinado e avaliado é o guard model
  `G`, que transforma um texto em decisão e análise de moderação.
- **Consequência:** o treinamento de um gerador `X` para produzir respostas
  seguras não está coberto diretamente pela base de comentários e é uma linha
  distinta.

## D-002 — Escopo da decisão da política

- **Status:** pendente.
- **Alternativas:** manter `hate/non_hate` sob política de grupos protegidos;
  ou adotar `offensive/non_offensive` como decisão principal e representar hate
  como subtipo.
- **Decisão necessária antes de:** auditoria definitiva de dados, criação de
  splits e treinamento.

## P-001 — Extensão da matriz com controles de SFT

- **Status:** proposta, não adotada.
- **Proposta:** explicitar `B2a` como SFT binário e `B2b` como SFT estruturado
  antes das condições DPO.
- **Motivação:** isolar o ganho de pós-treinamento do ganho adicional da
  estrutura.
- **Impacto:** exige revisão do roadmap canônico para evitar conflito de
  nomenclatura.

## P-002 — Pares sintéticos para DPO

- **Status:** proposta, condicionada.
- **Proposta:** usar o JSON gold como `chosen` e gerar `rejected` por
  corrupções controladas e plausíveis apenas no split de treino.
- **Condição:** as rejeitadas devem ter proveniência registrada e uma amostra
  precisa ser revisada por humanos; o teste gold e o challenge set não podem
  participar da geração de pares.

## D-003 — Papel de RLVR/GRPO no protocolo

- **Status:** confirmado como interpretação do roadmap vigente.
- **Decisão:** RLVR/GRPO com reward híbrido é uma condição experimental
  condicional, não um requisito de entrega. Sua execução depende de SFT/DPO e
  dos gates de validade da recompensa.
- **Consequência:** se uma condição menos complexa responder às perguntas do
  estudo com melhor relação evidência/custo, o protocolo recomenda parar antes
  de RLVR.
