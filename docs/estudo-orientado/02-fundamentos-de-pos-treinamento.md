# Fundamentos de pós-treinamento

Este capítulo organiza apenas os conceitos necessários para interpretar os
experimentos do estudo. O caminho é: um modelo aprende linguagem no
pré-treinamento, aprende a seguir exemplos no SFT e, depois, pode ser ajustado
por preferências ou recompensas. Nem todo pós-treinamento usa aprendizado por
reforço (*reinforcement learning*, RL).

## 1. Pré-treinamento e previsão do próximo token

No *pretraining*, o modelo ajusta seus parâmetros para atribuir alta
probabilidade ao próximo token observado. Isso produz conhecimento linguístico
e padrões gerais, mas o objetivo não especifica que a resposta deve obedecer a
uma política de segurança ou retornar o nosso schema. “Saber continuar texto”
é diferente de “executar uma tarefa de modo confiável”.

No estudo, o checkpoint pré-treinado ou já instruído é o ponto de partida, não
o objeto que será treinado do zero.

Referência: [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165).

## 2. Supervised fine-tuning (SFT)

No **ajuste fino supervisionado**, cada entrada vem acompanhada da saída
desejada. O modelo maximiza a probabilidade dessa resposta token a token. Um
SFT estruturado pode ensiná-lo a emitir `decision`, `target`, `attack`,
`context` e `evidence` no formato correto.

SFT ensina por imitação. Se os exemplos forem consistentes, ele é o primeiro
baseline treinado apropriado; se forem poucos ou ambíguos, o modelo também
imitará esses defeitos. SFT não exige reward model, PPO nem pares de
preferência.

Referência: [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155).

## 3. Aprendizado por preferências

Em vez de escrever uma única resposta ideal, um anotador pode comparar duas
respostas ao mesmo prompt e escolher `chosen` em vez de `rejected`. Esses pares
expressam uma ordem relativa: a resposta A segue melhor a política que B. Eles
podem vir de humanos, de regras, de IA ou de uma combinação dessas fontes.

Há duas formas principais de aproveitar os pares:

- treinar um **reward model** (RM), que aprende a atribuir um escore e depois
  orienta RL;
- otimizar diretamente a policy com uma loss de preferência, como DPO, sem um
  RM separado durante o treinamento da policy.

A ausência de um RM separado no DPO não elimina a supervisão: a informação de
preferência já está nos pares.

Referência: [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325).

## 4. RL básico

Em RL, um **agente** interage com um **ambiente**. O **estado** resume a situação,
a **ação** é uma escolha, a **policy** é a distribuição que escolhe ações e o
**reward** avalia o resultado. Uma trajetória amostrada é um *rollout*.

Para LLMs, o prompt e os tokens já gerados formam o estado; cada próximo token
é uma ação; a resposta completa é o rollout. O **return** é a recompensa
acumulada. A função de **value** estima o retorno esperado, e a **advantage**
mede quanto uma ação foi melhor ou pior que a expectativa. Em forma mínima:

$$
A_t = G_t - V(s_t)
$$

Se $A_t>0$, aumentar a probabilidade da ação tende a ser desejável; se $A_t<0$,
reduzi-la tende a ser desejável. Em tarefas de resposta única, o reward pode
chegar apenas ao fim e ser atribuído à sequência inteira.

Referência: [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html).

## 5. RLHF

**Reinforcement Learning from Human Feedback** (RLHF) é um pipeline, não um
algoritmo único. A versão clássica contém:

1. uma **preference dataset** com respostas comparadas por humanos;
2. um **reward model**, treinado para pontuar `chosen` acima de `rejected`;
3. a **policy**, modelo que gera novas respostas;
4. uma **reference model**, cópia congelada usada para limitar a deriva;
5. em PPO, um **critic** ou value model que estima retorno e advantage.

Durante RL, a policy gera rollouts; o RM os pontua; uma penalidade de distância
à referência modifica o reward; o critic estima advantages; e o otimizador
atualiza a policy. O RM separado é exigência dessa formulação de RLHF, não de
todo aprendizado por preferências. DPO remove esse estágio explícito; RLVR pode
substituí-lo por um verificador programático.

Referência: [InstructGPT](https://arxiv.org/abs/2203.02155).

## 6. PPO

**Proximal Policy Optimization** (PPO) atualiza a policy usando dados gerados
por uma versão anterior, sem permitir que uma única atualização se afaste
demais. Para a ação $a_t$ no estado $s_t$, define-se o *probability ratio*:

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
$$

O objetivo recortado é:

$$
L_{\mathrm{clip}}=\mathbb{E}_t\left[\min\left(
r_t A_t,\;\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t
\right)\right]
$$

O clipping limita o benefício de levar o ratio muito além do intervalo. Isso
estabiliza passos locais, mas não determina o que é uma resposta segura: essa
informação vem do reward. No estudo, PPO só faria sentido depois de demonstrar
que há reward e dados suficientes para justificar a complexidade.

Referência: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).

## 7. Divergência KL e penalidade

A divergência de Kullback–Leibler (KL) mede a diferença entre distribuições. Em
RLHF, ela ancora a policy treinada à reference policy, reduzindo alterações
extremas, perda de capacidades e exploração do RM. Uma forma conceitual do
reward por resposta é:

$$
R_{\mathrm{total}}(x,y)=R_{\mathrm{tarefa}}(x,y)
-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
$$

$\beta$ controla o compromisso: pequeno demais permite deriva; grande demais
impede aprender. No projeto, $R_{\mathrm{tarefa}}$ poderia combinar acerto
semântico e propriedades verificáveis, mas somente após testes contra atalhos.

Referência: [InstructGPT](https://arxiv.org/abs/2203.02155).

## 8. Três mecanismos diferentes

PPO clipping, KL e loss auxiliar podem coexistir, mas têm papéis distintos:

| Mecanismo | Atua sobre | Finalidade principal |
|---|---|---|
| PPO clipping | ratio entre policy nova e antiga | limitar o tamanho efetivo da atualização com os rollouts atuais |
| penalidade KL | distância à reference policy | preservar proximidade ao comportamento de referência |
| loss/gradiente auxiliar | dados supervisionados ou de pré-treino | preservar capacidades ou reforçar imitação enquanto se otimiza RL |

O experimento do InstructGPT que mistura gradientes de pré-treinamento é um
regularizador adicional. Não equivale à proposta deste estudo. Aqui, a questão
distintiva é se verificadores podem compor preferência ou reward sem degradar a
correção semântica; uma loss auxiliar é apenas uma possível decisão de
engenharia.

## 9. LoRA

**Low-Rank Adaptation** (LoRA) congela o peso original e aprende uma atualização
de baixa dimensão:

$$
\Delta W = BA, \qquad \operatorname{rank}(\Delta W)\ll
\min(\operatorname{dim}(W))
$$

Isso reduz parâmetros treináveis e memória. LoRA pode implementar SFT, DPO ou a
policy de RL, mas não define o objetivo de alinhamento, o reward ou a origem dos
dados. É uma técnica de eficiência, ortogonal ao método de supervisão.

Referência: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).

## 10. Alternativas e extensões

**DPO.** Direct Preference Optimization transforma pares `chosen/rejected` em
uma loss que favorece a resposta escolhida relativamente à policy de
referência:

$$
L_{\mathrm{DPO}}=-\log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y^+\mid x)}{\pi_{\mathrm{ref}}(y^+\mid x)}-
\log\frac{\pi_\theta(y^-\mid x)}{\pi_{\mathrm{ref}}(y^-\mid x)}
\right]\right)
$$

Não há rollout online, RM ou critic separados. Ainda é necessário construir
preferências válidas e controlar a distância à referência. Referência:
[Direct Preference Optimization](https://arxiv.org/abs/2305.18290).

**RLAIF e Constitutional AI.** Em *Reinforcement Learning from AI Feedback*, um
modelo gera preferências segundo princípios escritos. Constitutional AI combina
autocrítica/revisão supervisionada e feedback de IA para RL. Reduz a demanda de
rótulos humanos, mas transfere risco para a constituição e o modelo avaliador.
Referência: [Constitutional AI](https://arxiv.org/abs/2212.08073).

**Safe RLHF.** Separa helpfulness e segurança em sinais de recompensa/custo e
otimiza sob uma restrição de segurança. É relevante quando uma média única
esconde o conflito entre utilidade e dano. Referência:
[Safe RLHF](https://arxiv.org/abs/2310.12773).

**RLVR e GRPO.** *Reinforcement Learning with Verifiable Rewards* usa uma
recompensa computável, comum em matemática e código, em vez de um RM aprendido.
GRPO estima vantagens comparando grupos de respostas e dispensa um critic do
tamanho da policy. RLVR é a família de supervisão; GRPO é uma forma de
otimização. Neste estudo, a recompensa é apenas **parcialmente** verificável,
pois decisão, alvo e contexto continuam semânticos. Referências:
[DeepSeekMath](https://arxiv.org/abs/2402.03300) e
[Tülu 3](https://arxiv.org/abs/2411.15124).

## 11. Comparação operacional

| Método | Dados necessários | Modelos/elementos auxiliares | Custo relativo |
|---|---|---|---|
| SFT | exemplos com saída desejada | nenhum durante a otimização | baixo |
| DPO | pares `chosen/rejected` | reference policy congelada | baixo a médio |
| RLHF com PPO | preferências e rollouts | RM, referência e critic | alto |
| RLAIF/CAI | princípios, respostas e preferências de IA | modelo de feedback; no RL, RM e critic | alto |
| Safe RLHF | preferências de utilidade e segurança | reward/cost models, referência e critic | alto |
| RLVR com GRPO | prompts, múltiplos rollouts e verificador | referência e executor do reward; sem RM/critic clássico | médio a alto |

“Custo” resume memória, geração e complexidade operacional, não qualidade. Para
o roadmap, SFT é o controle treinado mais simples; DPO testa preferências sem
RL online; RLVR/GRPO só entra depois que a recompensa híbrida e seus gates forem
validados. A definição dos dados e das métricas está no
[próximo capítulo](03-dados-verificacao-e-avaliacao.md).
