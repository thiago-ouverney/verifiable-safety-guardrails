# Estado atual e decisões abertas

> **Fonte de verdade para o andamento do estudo.** Atualize este documento e o
> [roadmap](04-roadmap-experimental.md) quando uma decisão metodológica ou um
> gate mudar.

## Objetivo vigente

Investigar se um *guard model* em português brasileiro, pós-treinado com
supervisão semântica e propriedades parcialmente verificáveis, pode melhorar
auditabilidade e robustez sem confundir conformidade formal com correção
semântica.

O entregável é um protocolo reprodutível, modelo(s), avaliação independente,
análise de erros e limitações — não apenas um checkpoint.

## Fatos confirmados

- O baseline recebe texto, solicita uma análise estruturada e calcula métricas
  de classificação e de cinco verificadores determinísticos.
- Há backends para OpenAI, Ollama e Hugging Face; o schema registra decisão,
  alvo, tipo de alvo, ataque, contexto e evidência.
- A tarefa principal adotada para a HateBR é `offensive/non_offensive`.
- O pipeline compartilhado usa `offensive/non_offensive`; decisões ofensivas
  exigem evidência literal e decisões não ofensivas exigem evidência vazia.
- A decisão 0004 define três rotas independentes no Notebook 2: GPT A, GPT B e
  Qwen inicial. Os três recebem o mesmo texto e gold binário; as chamadas ficam
  desativadas por padrão.
- O Notebook 3 recalcula conformidade, mede acordo GPT A/B e monta candidatos
  anônimos. No contrato `human-review-v3`, o Qwen inicial permanece apenas como
  diagnóstico e proveniência; não existe uma segunda passagem do Qwen.
- O pacote humano é um XLSX com proveniência imutável e status `pending`,
  `approved`, `corrected` ou `rejected`. Somente decisão humana concluída cria
  gold estruturado no Notebook 4.
- Os Notebooks 2, 3 e 4 e os módulos compartilhados de revisão, workbook e
  curadoria estão implementados. No `pilot_080`, GPT A, GPT B e Qwen produziram
  240 respostas sem erro de chamada; o pacote `human-review-v3` foi concluído
  com 72 aprovações, oito correções e zero rejeições.
- O Notebook 4 validou hashes e materializou 80 linhas de gold estruturado. O
  split agrupado por `links_post` contém 5.326 casos de treino, 863 de
  calibração e 811 de teste, sem grupo atravessando conjuntos.
- `data/HateBR.csv` contém 7.000 exemplos com IDs únicos e classes balanceadas;
  o Notebook 1 usa essa fonte diretamente, sem executar modelos.
- O Notebook 1 cria somente em memória splits estratificados 80/10/10 por ID,
  com seed 42. Esse split permanece diagnóstico; o split experimental agrupado
  já foi materializado pelo Notebook 4.
- O fixture versionado contém seis exemplos sintéticos. Ele valida integração,
  não generalização nem qualidade científica.
- O Notebook 5 e `src/post_training.py` implementam o runner do primeiro piloto
  aberto. Smokes isolados de SFT e DPO validaram treino e recarga de adapters na
  VM, mas não constituem condições científicas comparáveis.
- O registro do Notebook 5 marca os baselines, SFT binário e a ablação DPO de
  label invertido como prontos para execução, ainda sem resultados importados.
  SFT estruturado, DPO científico e RLVR/GRPO permanecem bloqueados.

## Estado por gate

| Gate | Estado | Evidência atual |
|---|---|---|
| Baseline observacional | concluído para desenvolvimento | código, fixture e métricas em `offensive/non_offensive` |
| Escopo principal | adotado operacionalmente; aderência acadêmica em revisão | `offensive/non_offensive` está registrado, mas difere do constructo de discurso de ódio da proposta |
| Exploração e split inicial da HateBR | concluído para a versão exploratória | Notebook 1 executado, com outputs agregados e split em memória validado |
| Política e taxonomia v1 | concluído para implementação; revisão de constructo pendente | decisão 0002, schema, prompt, verificadores e 80 linhas de gold piloto |
| Anotação multimodelo v3 | piloto de 80 concluído | 80 respostas por rota, sem erro de chamada, com proveniência preservada |
| Pacote XLSX humano v3 | concluído no piloto | 80 decisões: 72 aprovadas, oito corrigidas e zero rejeitadas |
| Ingestão humana e split agrupado | concluído no piloto | hashes válidos e split 5.326/863/811 sem leakage de grupo |
| Gold estruturado humano | piloto concluído; escala pendente | 80 linhas materializadas em `structured_gold_reviewed_v3.csv` |
| Challenge set funcional | pendente | fenômenos estão descritos, conjunto não existe |
| B0/B1 comparáveis | pendente | o smoke test não constitui avaliação independente |
| SFT, DPO e RLVR | preflight técnico parcial; condições científicas pendentes | runner e smokes de SFT/DPO existem; nenhum resultado comparável foi importado e RLVR segue bloqueado |

## Decisões abertas

1. **Constructo principal:** `offensive/non_offensive` será tarefa auxiliar de
   uma avaliação de discurso de ódio, ou a proposta acadêmica será reformulada
   para linguagem ofensiva?
2. **Escala e taxonomia:** as oito correções do `pilot_080` justificam mudar o
   contrato antes de ampliar o gold? Quantas decisões humanas são necessárias
   para treino estruturado e avaliação independente?
3. **Reward model aprendido:** haverá uma condição explícita para sustentar a
   comparação prometida na proposta, ou essa alegação será restringida?
4. **Matriz experimental:** a matriz canônica é a do roadmap: B0 classificação
   direta, B1 saída estruturada, B2 SFT estruturado, B3 DPO sem verificadores,
   B4 DPO híbrido e B5 RLVR/GRPO híbrido. Propostas alternativas só passam a
   valer após revisão explícita do roadmap.

## Próximo passo obrigatório

Analisar as oito correções humanas e as divergências do `pilot_080`, decidir
como `offensive/non_offensive` se relaciona ao endpoint de discurso de ódio e
registrar a decisão de escala antes de tratar qualquer execução do Notebook 5
como experimento científico. A análise bibliográfica e de aderência está em
[Evidências documentais e trilha de leitura](08-evidencias-documentais-e-leituras.md).

## Regra de manutenção

Use os termos abaixo com precisão:

- **fato confirmado:** implementado e verificável no código ou em artefato
  identificado;
- **proposta:** alternativa ainda em discussão, sem alegação de execução;
- **decisão adotada:** escolha registrada em `docs/decisoes/` e refletida no
  roadmap;
- **resultado científico:** métrica obtida em protocolo aprovado, com dados e
  avaliação independentes.
