# Roadmap experimental

Este arquivo é o checklist vivo do estudo. Ele registra dependências e critérios
de conclusão, não datas nem atas de reunião. Um item marcado significa que o
artefato existe e satisfaz a definição de conclusão do grupo; não significa que
o estudo inteiro validou aquela abordagem.

## Estado atual

O repositório já executa um baseline estrutural observacional: classificação
por LLM, saída tipada, cinco verificadores determinísticos e métricas. Há seis
exemplos sintéticos, um fixture completo e duas inferências bem-sucedidas
persistidas do Qwen 2.5 3B. O pipeline ainda não executa SFT, DPO, RLHF ou
RLVR/GRPO e os verificadores ainda não são usados como reward.

## Próximo passo imediato

Escrever a **política operacional e a taxonomia v1** antes de ampliar dados ou
treinar modelos. Ela deve definir, com exemplos positivos, negativos e
limítrofes, pelo menos: grupo protegido, alvo individual, ataque direto,
estereótipo, ameaça, exclusão, citação, fala reportada, contradiscurso,
ambiguidade e tratamento de evidência. O resultado deve poder orientar dois
anotadores sem depender de uma decisão improvisada caso a caso.

## 1. Fundação observacional

- [x] Baseline estrutural e pipeline offline.
- [x] Primeiros verificadores determinísticos.

**Concluído quando:** o mesmo fixture percorre entrada, análise, validação,
verificação e métricas de forma reproduzível, e falhas ficam registradas sem
interromper o lote. Esse gate já foi atendido para desenvolvimento; desempenho
científico ainda não foi demonstrado.

## 2. Política e dados

- [ ] Política operacional e taxonomia v1.
- [ ] Seleção e auditoria do dataset PT-BR.
- [ ] Piloto de anotação estruturada.

**Concluído quando:** a política está versionada; origem, licença, composição,
duplicatas, riscos éticos e limitações do dataset foram auditados; e um piloto
multi-anotador produziu todos os campos do schema, desacordos, adjudicação e
medidas de acordo. O piloto também deve indicar quais categorias precisam ser
fundidas, divididas ou redefinidas.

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
inventado com `target_type` formalmente consistente; saída sempre `non_hate`
para satisfazer coerências; e respostas excessivamente longas que incluem o
texto inteiro como evidência.

## 4. Pós-treinamento por complexidade crescente

- [ ] SFT estruturado.
- [ ] DPO com preferências humanas ou híbridas.
- [ ] RLVR/GRPO com recompensa verificável.

**Concluído quando:** cada método usa splits sem leakage, hiperparâmetros e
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
- **leakage:** exemplos ou templates atravessam splits e etapas de supervisão;
- **custo e instabilidade:** RL consome geração e GPU sem ganho sobre SFT/DPO;
- **deriva de escopo:** taxonomia muda entre anotação, treino e avaliação.

Cada execução deve registrar versão de dados, código, modelo, prompt, schema,
semente, parâmetros de geração e hardware. Os requisitos completos de dados e
métricas estão em [Dados, verificação e avaliação](03-dados-verificacao-e-avaliacao.md).

## Decisões pendentes

1. Qual dataset PT-BR oferece licença, cobertura e qualidade suficientes?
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
