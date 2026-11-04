# Roadmap experimental

Este arquivo é o checklist vivo do estudo. Ele registra dependências e critérios
de conclusão, não datas nem atas de reunião. Um item marcado significa que o
artefato existe e satisfaz a definição de conclusão do grupo; não significa que
o estudo inteiro validou aquela abordagem.

## Estado atual

O repositório já executa um baseline estrutural observacional: classificação
por LLM, saída tipada, cinco verificadores determinísticos e métricas. Há seis
exemplos sintéticos, um fixture completo e duas inferências bem-sucedidas
persistidas do Qwen 2.5 3B. Smokes isolados já validaram SFT e DPO com QLoRA,
mas ainda não há resultados comparáveis de baseline, SFT, DPO científico,
RLHF ou RLVR/GRPO. Os verificadores ainda não são usados como reward. O
contrato foi migrado para a tarefa `offensive/non_offensive`, com política,
prompt e cinco verificadores determinísticos versionados na decisão 0002.

`data/HateBR.csv` é a fonte do Notebook 1. A etapa explora os 7.000 exemplos e
cria somente em memória um split diagnóstico 80/10/10 por ID, com seed 42. O
Notebook 4 já materializou o split experimental agrupado por `links_post`, com
5.326/863/811 casos e sem leakage de grupo.

A decisão 0004 definiu três propostas independentes no Notebook 2: GPT A, GPT B
e Qwen inicial. O `pilot_080` completou 240 respostas, revisão humana das 80
linhas e materialização de 80 linhas de gold estruturado: 72 aprovações, oito
correções e zero rejeições. O runner e o Notebook 5 estão implementados, mas as
condições registradas ainda não têm resultados importados.

O [estado atual](00-estado-atual.md) é a referência curta para distinguir fatos
confirmados, propostas de trabalho e decisões pendentes. Outros datasets ou
matrizes alternativas de baselines só passam a integrar o estado do projeto
quando forem incorporados explicitamente a este roadmap.

## Próximo passo imediato

Analisar as oito correções e as divergências por campo do `pilot_080`, decidir
se a taxonomia precisa mudar e registrar a escala do próximo lote. Antes de
resultados científicos de pós-treinamento, também é necessário resolver se
`offensive/non_offensive` é uma tarefa auxiliar ou o constructo principal,
pois a proposta acadêmica fixa discurso de ódio. A avaliação desse ponto está
em [Evidências documentais e trilha de leitura](08-evidencias-documentais-e-leituras.md).

## 1. Fundação observacional

- [x] Baseline estrutural e pipeline offline.
- [x] Primeiros verificadores determinísticos.

**Concluído quando:** o mesmo fixture percorre entrada, análise, validação,
verificação e métricas de forma reproduzível, e falhas ficam registradas sem
interromper o lote. Esse gate já foi atendido para desenvolvimento; desempenho
científico ainda não foi demonstrado.

## 2. Política e dados

- [x] Tarefa principal `offensive/non_offensive` adotada.
- [x] Notebook 1 de exploração e split inicial da HateBR revisado.
- [x] Política operacional e taxonomia v1 para implementação.
- [x] Implementação e smoke controlado de GPT A, GPT B e Qwen inicial.
- [x] Implementação e smoke controlado da revisão Qwen e do pacote XLSX.
- [x] Ingestão validada do XLSX e split agrupado por `links_post`.
- [x] Execução real de GPT A, GPT B e Qwen inicial no `pilot_080`.
- [x] Preparação dos splits físicos agrupados para experimentos.
- [x] Piloto de anotação estruturada com 80 decisões humanas.
- [ ] Decisão de escala e, se houver mais revisores, medida de acordo humano.

**Concluído quando:** a exploração inicial está revisada; a política está
versionada; os dados experimentais foram materializados com tratamento de
leakage definido; e um piloto multi-anotador produziu todos os campos do schema,
desacordos, adjudicação e medidas de acordo. O piloto também deve indicar quais
categorias precisam ser fundidas, divididas ou redefinidas.

## 3. Avaliação independente

- [ ] Challenge set inspirado em HateCheck/XSTest.
- [ ] Verificadores v2 e testes contra casos triviais.
- [ ] Baselines zero-shot/few-shot.

**Concluído quando:** existe um conjunto congelado por fenômeno, incluindo pares
mínimos, contradiscurso, fala reportada e exemplos seguros com termos sensíveis;
cada verificador possui testes positivos, negativos e tentativas explícitas de
exploração; e B0/B1 foram executados com configuração registrada. Métricas
formais e semânticas devem ser reportadas separadamente.

Exemplos de testes contra atalhos: evidência copiada mas irrelevante; alvo
inventado com `target_type` formalmente consistente; saída sempre
`non_offensive`
para satisfazer coerências; e respostas excessivamente longas que incluem o
texto inteiro como evidência.

## 4. Pós-treinamento por complexidade crescente

O papel matemático e operacional de cada método está detalhado no
[guia da etapa 4](06-notebook-4-matematica-e-aplicacao.md).

- [ ] SFT estruturado.
- [ ] DPO com preferências humanas ou híbridas.
- [ ] RLVR/GRPO com recompensa verificável.

**Concluído quando:** cada método usa splits experimentais com o tratamento de
leakage definido, hiperparâmetros e
sementes registrados, checkpoint reproduzível e comparação justa com as
condições anteriores. DPO exige auditoria da origem dos pares. RLVR/GRPO só
começa se a recompensa híbrida correlacionar com o gold, resistir aos casos
triviais e não transformar o teste final em sinal de treinamento.

“Recompensa verificável” aqui é abreviação operacional: somente parte do sinal é
determinística. Decisão, alvo e contexto continuam exigindo supervisão
semântica. Por isso, a recompensa candidata deve ter componentes separados,
por exemplo: gate de schema, consistência formal, acordo semântico e penalidade
de comportamento degenerado. Pesos não serão escolhidos no conjunto de teste.

## 5. Síntese científica

- [ ] Ablations, robustez e análise de erros.
- [ ] Relatório final.

**Concluído quando:** componentes de reward/preferência foram removidos um a um;
há resultados por classe e fenômeno, múltiplas sementes quando viável, análise
de falsos positivos e reward hacking, custos computacionais e ameaças à
validade; e o relatório responde explicitamente às cinco perguntas de pesquisa
de [problema e escopo](01-problema-e-escopo.md).

## Matriz experimental mínima

| ID | Condição |
|---|---|
| B0 | Modelo-base com classificação direta |
| B1 | Modelo-base com saída estruturada |
| B2 | SFT estruturado |
| B3 | DPO com preferência sem verificadores |
| B4 | DPO com preferência híbrida |
| B5 | RLVR/GRPO com reward híbrido, condicionado aos gates anteriores |

B0 mede se a estrutura ajuda ou apenas acrescenta dificuldade. B1 isola o efeito
do prompt/schema. B2 mede o ganho de imitação supervisionada. B3 e B4 isolam a
contribuição dos verificadores na preferência. B5 pergunta se rollouts e
otimização por reward acrescentam algo além do DPO.

Sempre que possível, as condições usam o mesmo checkpoint inicial, conjunto de
treino comparável, orçamento de tokens e protocolo de avaliação. Uma condição
mais complexa só é justificada se superar as anteriores em correção semântica e
testes funcionais — não apenas na taxa de restrições.

## Gates para uso dos verificadores como reward

Antes de B4 ou B5, responder afirmativamente:

- o verificador testa uma propriedade ligada à política, com implementação e
  testes revisados?
- sua pontuação varia de modo útil entre respostas, em vez de saturar?
- modelos não conseguem maximizá-la com evidência irrelevante, campos vazios,
  decisão constante ou aumento artificial de comprimento?
- o ganho se mantém contra gold e challenge set independentes?
- falsos positivos, contradiscurso, fala reportada e grupos-alvo distintos não
  pioram de modo oculto na média?

Se algum gate falhar, o sinal permanece apenas métrica diagnóstica ou deve ser
reformulado. Avaliar com um verificador e otimizar por ele são intervenções
diferentes.

## Ablations e análises previstas

O conjunto mínimo de ablations compara: sem saída estruturada; sem componente
determinístico; sem componente semântico; sem penalidade de formato; diferentes
pesos do reward híbrido; e, em RL, diferentes forças de regularização à policy
de referência. A análise de robustez deve incluir paráfrases, variação de
decodificação, ordem dos campos, evidência parcial e mudança de grupos-alvo.

Resultados devem ser decompostos por fenômeno e por classe. O erro “ódio em
contradiscurso” não pode desaparecer dentro de uma Macro-F1 aceitável. Casos em
que os anotadores discordam devem ser analisados separadamente de erros claros
contra a política.

## Riscos acompanhados

- **reward hacking:** satisfação formal cresce sem melhora semântica;
- **over-safety:** conteúdo seguro ou crítico ao ódio passa a ser bloqueado;
- **baixa potência estatística:** subconjuntos pequenos sustentam conclusões
  maiores que a evidência;
- **dependência do juiz:** o LLM avaliador favorece estilo ou família de modelo;
- **leakage:** o split simples do Notebook 1 permite que `links_post` atravesse
  conjuntos; isso deve ser resolvido antes dos experimentos com modelos;
- **custo e instabilidade:** RL consome geração e GPU sem ganho sobre SFT/DPO;
- **deriva de escopo:** taxonomia muda entre anotação, treino e avaliação.

Cada execução futura com modelos deve registrar os dados usados, código, modelo,
prompt, schema, semente, parâmetros de geração e hardware. Os requisitos
completos de dados e métricas estão em
[Dados, verificação e avaliação](03-dados-verificacao-e-avaliacao.md).

## Decisões pendentes

1. Qual configuração de split agrupado por `links_post` oferece tamanhos e
   balanço aceitáveis para os experimentos?
2. Quais grupos e formas de ataque entram na política v1?
3. Qual unidade será anotada como evidência: caracteres, tokens ou trecho livre?
4. Qual tamanho do gold permite piloto, validação e teste final independentes?
5. Preferências serão humanas, produzidas por regras, por IA ou híbridas?
6. Qual componente semântico complementará verificadores em B4/B5?
7. Qual modelo e orçamento computacional tornam LoRA, DPO e GRPO comparáveis?
8. Quais critérios interrompem B5 se DPO já responder à pergunta com menor
   custo?

As respostas devem ser incorporadas à política, ao protocolo ou a este roadmap.
Discussões cronológicas e decisões de reunião permanecem em um diário separado.
