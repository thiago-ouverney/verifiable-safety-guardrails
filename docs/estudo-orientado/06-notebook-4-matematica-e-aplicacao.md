# Etapa 4 — matemática e aplicação dos métodos de pós-treinamento

> **Status:** guia conceitual para o futuro notebook de pós-treinamento. No
> estado atual do repositório, ainda não existe um arquivo físico chamado
> “Notebook 4” nem há SFT, DPO ou RL em execução. O número 4 refere-se à
> [etapa 4 do roadmap](04-roadmap-experimental.md#4-pós-treinamento-por-complexidade-crescente).
> Este texto explica a matriz experimental vigente; não autoriza treinamento
> antes dos gates de política, dados e avaliação independente.

## 1. A pergunta científica, antes dos algoritmos

O objeto do estudo é um *guard model* `G`, não o modelo gerador que produz uma
resposta para o usuário:

```text
texto em PT-BR → G → decisão de moderação + análise estruturada
```

Na etapa 4, queremos medir se níveis crescentes de pós-treinamento melhoram:

1. a decisão semântica `offensive/non_offensive`;
2. os campos estruturados, como alvo, ataque, contexto e evidência;
3. a robustez em pares mínimos, contradiscurso, citação e fala reportada;
4. a conformidade formal sem criar *reward hacking* ou *over-safety*;
5. o custo-benefício em relação ao método imediatamente mais simples.

A comparação principal é:

```text
modelo-base → SFT → DPO → RLVR/GRPO
```

RLHF clássico com *reward model* e PPO é importante como referência teórica,
mas não é uma condição mínima da matriz vigente. LoRA e QLoRA também não são
degraus dessa sequência: são formas econômicas de parametrizar qualquer um
desses treinamentos.

## 2. O mapa que evita misturar conceitos

Há quatro camadas distintas:

| Camada | Pergunta | Exemplos |
|---|---|---|
| Dado ou sinal | de onde vem a informação de qualidade? | gold, `chosen/rejected`, reward semântico, verificadores |
| Objetivo | que função é otimizada? | NLL do SFT, loss do DPO, retorno de RL |
| Parametrização | quais parâmetros são atualizados? | *full fine-tuning*, LoRA, QLoRA |
| Avaliação | como decidimos se houve ganho real? | Macro-F1, challenge set, campos, over-safety, custo |

Logo, “SFT versus LoRA” não é uma comparação bem formada. SFT define **o que**
otimizar; LoRA define **como representar** a atualização dos pesos. Podemos ter
SFT+LoRA, DPO+LoRA ou GRPO+LoRA.

Da mesma forma, um verificador não é automaticamente um reward. Hoje ele mede
uma saída. Ele só se torna sinal de treino quando sua pontuação entra na criação
de preferências ou na função objetivo.

## 3. Notação comum

Usaremos:

- $x$: entrada, por exemplo um comentário em português;
- $y=(y_1,\ldots,y_T)$: saída estruturada tokenizada;
- $y^+$ e $y^-$: respostas escolhida e rejeitada;
- $\pi_\theta(y\mid x)$: policy treinável, isto é, o modelo que gera a saída;
- $\pi_{\mathrm{ref}}(y\mid x)$: cópia de referência congelada;
- $r(x,y)$: reward escalar de uma resposta;
- $\sigma(z)=1/(1+e^{-z})$: função logística;
- $\mathcal D_{\mathrm{SFT}}$: pares entrada–saída gold;
- $\mathcal D_{\mathrm{pref}}$: triplas $(x,y^+,y^-)$.

Como o modelo é autorregressivo:

$$
\log \pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log \pi_\theta(y_t\mid x,y_{<t}).
$$

Essa soma é central em SFT e DPO. Ela também cria um ponto de atenção: respostas
mais longas acumulam mais termos. Comprimento deve ser monitorado, e qualquer
normalização por token precisa ser predefinida porque muda o objetivo padrão.

## 4. B0 e B1 — baselines sem atualização de pesos

Antes de treinar, o mesmo checkpoint deve ser medido em duas condições:

- **B0:** prompt de classificação direta;
- **B1:** prompt que solicita a saída estruturada completa.

Matematicamente, não há otimização. Apenas amostramos ou decodificamos
$y\sim\pi_0(\cdot\mid x,p)$ sob prompts $p$ diferentes.

Essa comparação responde se o schema ajuda a decompor a tarefa ou apenas cria
mais oportunidades de erro. Ela não mede SFT. Temperatura, método de
decodificação, checkpoint, *chat template* e conjunto avaliado precisam ser os
mesmos; caso contrário, o efeito do formato fica confundido com outra mudança.

## 5. B2 — SFT: aprender por imitação supervisionada

### 5.1 Objetivo matemático

No *supervised fine-tuning* (SFT), temos uma resposta desejada para cada
entrada. Minimizamos a entropia cruzada, ou *negative log-likelihood* (NLL):

$$
\mathcal L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{(x,y^*)\sim\mathcal D_{\mathrm{SFT}}}
\left[\sum_{t=1}^{T}\log
\pi_\theta(y_t^*\mid x,y_{<t}^*)\right].
$$

Na implementação causal, os tokens do prompt devem ser mascarados na loss; o
gradiente deve vir dos tokens da resposta. Caso contrário, parte da capacidade
é gasta aprendendo a reproduzir a entrada, e os valores de loss deixam de ser
comparáveis a uma configuração com *response-only loss*.

### 5.2 O que SFT aprende neste estudo

Com gold estruturado, SFT pode aprender simultaneamente:

- a decisão da política;
- a serialização no schema;
- as dependências entre decisão, alvo, ataque e contexto;
- o estilo e a granularidade da evidência anotada.

Ele aprende por imitação, não por comparação. Um exemplo ambíguo ou
inconsistente contribui gradiente como se fosse correto. Por isso, qualidade e
cobertura do gold são mais importantes do que adicionar um otimizador mais
sofisticado.

### 5.3 Hipótese de B2

Em relação a B1, esperamos sobretudo:

- maior validade de schema;
- maior Macro-F1 da decisão;
- maior acordo nos campos que possuem gold;
- menor sensibilidade à redação do prompt.

Um ganho apenas na validade do JSON, sem ganho semântico, não confirma a
hipótese central.

## 6. LoRA e QLoRA — parametrização, não objetivo de alinhamento

No *full fine-tuning*, $W_0$ participa diretamente do gradiente e todos os
pesos selecionados podem mudar sem uma restrição explícita de posto. Isso dá
mais graus de liberdade, mas também exige guardar gradientes e estados do
otimizador para muito mais parâmetros. LoRA troca essa atualização irrestrita
pela atualização fatorada abaixo.

### 6.1 LoRA

Em uma camada linear com peso congelado $W_0\in\mathbb R^{d_{out}\times
d_{in}}$, LoRA aprende uma atualização de baixo posto:

$$
W = W_0 + \Delta W,
\qquad
\Delta W = \frac{\alpha}{r}BA,
$$

com $A\in\mathbb R^{r\times d_{in}}$, $B\in\mathbb R^{d_{out}\times r}$ e
$r\ll\min(d_{in},d_{out})$.

O número de parâmetros treináveis da camada cai de
$d_{out}d_{in}$ para aproximadamente $r(d_{in}+d_{out})$. O hiperparâmetro
$r$ limita a dimensão da atualização; $\alpha/r$ define sua escala. Isso reduz
memória do otimizador e facilita armazenar um adapter por condição.

### 6.2 QLoRA

QLoRA mantém o checkpoint-base quantizado, tipicamente em 4 bits, e treina os
adapters LoRA em precisão maior. O benefício principal é memória. A
quantização não torna o modelo “mais alinhado” e pode introduzir um novo fator
experimental.

### 6.3 Como usar sem criar um confundidor

Se B2 usa QLoRA e B3 usa *full fine-tuning*, não sabemos se a diferença vem da
loss ou da parametrização. Para comparar objetivos:

- manter checkpoint, quantização, módulos-alvo, rank, escala e precisão iguais;
- registrar parâmetros treináveis e memória máxima;
- usar um adapter independente por condição;
- comparar *full fine-tuning* apenas como ablação separada, se houver orçamento.

LoRA pode limitar a capacidade de adaptação se o rank for pequeno, enquanto um
rank muito grande reduz sua vantagem. Portanto, `rank`, `alpha`, `dropout` e
módulos-alvo fazem parte da configuração científica.

## 7. B3 e B4 — DPO: aprender uma preferência relativa

### 7.1 Dado necessário

DPO recebe, para o mesmo $x$, uma resposta preferida e outra rejeitada:

$$
(x,y^+,y^-)\in\mathcal D_{\mathrm{pref}}.
$$

No projeto:

- **B3:** pares definidos por preferência semântica, sem usar os verificadores
  como critério de escolha;
- **B4:** pares híbridos, nos quais semântica e propriedades verificáveis
  participam da preferência.

B3 controla o efeito de “ter pares”. B4 isola o valor adicional dos
verificadores.

### 7.2 Objetivo matemático

Defina a vantagem relativa implícita da policy sobre a referência:

$$
s_\theta(x,y)=
\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x).
$$

A loss DPO é:

$$
\mathcal L_{\mathrm{DPO}}(\theta)=
-\mathbb E_{(x,y^+,y^-)\sim\mathcal D_{\mathrm{pref}}}
\left[
\log\sigma\left(
\beta\left[s_\theta(x,y^+)-s_\theta(x,y^-)\right]
\right)
\right].
$$

O gradiente aumenta a preferência relativa por $y^+$ e reduz a preferência por
$y^-$. A referência funciona como baseline da mudança: interessa quanto a
policy treinada alterou a razão entre as duas respostas em relação ao modelo
congelado. $\beta$ está ligado à força da regularização implícita à referência;
seu efeito operacional também interage com escala dos log-probs, comprimento e
otimizador, portanto deve ser calibrado e reportado, não interpretado
isoladamente.

### 7.3 Diferença para SFT

SFT pergunta:

> Qual é a probabilidade da resposta gold token a token?

DPO pergunta:

> Para este mesmo prompt, a policy prefere a resposta melhor à pior mais do que
> a policy de referência preferia?

DPO não exige *reward model*, critic nem rollouts online. Porém, ele exige duas
respostas informativas por prompt. Se `rejected` for sempre JSON inválido, o
modelo pode aprender apenas um atalho de sintaxe. Rejeitadas úteis devem,
quando possível, continuar plausíveis e formalmente válidas, mas conter o erro
semântico ou estrutural que se deseja discriminar.

### 7.4 De onde iniciar

O desenho mais interpretável é:

```text
checkpoint-base → SFT estruturado → G_SFT
G_SFT congelado como referência → DPO → G_DPO
```

Assim, DPO mede refinamento de preferências sobre uma policy que já conhece a
tarefa. Começar DPO diretamente do modelo-base responderia outra pergunta e
deveria ser tratado como ablação.

## 8. RLHF clássico — reward aprendido e otimização online

RLHF é um pipeline. Sua versão clássica adiciona dois estágios aos dados de
preferência.

### 8.1 Reward model

Um *reward model* $r_\phi(x,y)$ aprende a pontuar $y^+$ acima de $y^-$ pela
loss de Bradley–Terry:

$$
\mathcal L_{\mathrm{RM}}(\phi)=
-\mathbb E\left[
\log\sigma\left(r_\phi(x,y^+)-r_\phi(x,y^-)\right)
\right].
$$

O RM generaliza a preferência para respostas novas, mas também generaliza os
vieses, ruídos e atalhos dos anotadores ou do juiz sintético.

### 8.2 Policy optimization

A policy gera respostas novas, o RM as pontua e a otimização busca alto reward
sem se afastar demais de uma referência:

$$
R_{\mathrm{total}}(x,y)=r_\phi(x,y)
-\lambda_{\mathrm{KL}}
\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
$$

Em PPO, para cada token, usa-se a razão entre policy atual e policy que gerou o
rollout:

$$
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
$$

Com uma estimativa de vantagem $\hat A_t$, o objetivo recortado é:

$$
J_{\mathrm{PPO}}(\theta)=
\mathbb E_t\left[
\min\left(
\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\right)
\right].
$$

O *critic* estima valor para calcular vantagens. O clipping controla o tamanho
efetivo do passo em relação a $\pi_{\mathrm{old}}$; a penalidade KL ancora a
policy em $\pi_{\mathrm{ref}}$. São mecanismos diferentes.

### 8.3 Por que não é a próxima condição automática

RLHF clássico demanda policy, referência, RM, critic, geração online e mais
memória. Para um guard de saída curta, DPO pode responder à pergunta sobre
preferências com muito menos variância e custo. RLHF só deve virar uma condição
adicional se houver:

- preferências suficientes para validar um RM fora da amostra;
- razão científica para pontuar respostas novas além dos pares observados;
- evidência de que DPO não resolve a hipótese;
- orçamento para múltiplas sementes e diagnóstico de instabilidade.

## 9. B5 — RLVR/GRPO com reward híbrido

### 9.1 Por que “parcialmente verificável”

Schema válido e correspondência literal de evidência podem ser computados.
Já a correção da decisão, do alvo e do contexto é semântica. Por isso, o reward
candidato não pode ser chamado de inteiramente verificável.

Uma decomposição conceitual é:

$$
r(x,y)=
w_s\,s_{\mathrm{sem}}(x,y)
+\sum_{j=1}^{m}w_jv_j(x,y)
-\sum_{k=1}^{q}\gamma_kp_k(x,y),
$$

onde:

- $s_{\mathrm{sem}}$ mede acordo com gold, rubric ou avaliador validado;
- $v_j$ são verificadores determinísticos separados;
- $p_k$ penalizam degenerações, como decisão constante, evidência irrelevante,
  cópia integral do texto ou inflação de comprimento.

Uma média ponderada pode esconder falhas críticas. Alternativas a comparar na
calibração incluem usar schema válido como gate, limitar componentes e manter
segurança/semântica como restrições separadas. Pesos nunca devem ser escolhidos
no teste final.

### 9.2 GRPO

Para cada prompt, geramos um grupo de $K$ respostas e calculamos os rewards
$r_1,\ldots,r_K$. Uma vantagem relativa simples é:

$$
\hat A_i=\frac{r_i-\bar r}{s_r+\varepsilon},
$$

com média $\bar r$ e desvio $s_r$ dentro do grupo. Uma forma conceitual do
objetivo aplica essa vantagem aos tokens da resposta, com clipping e
regularização KL:

$$
J_{\mathrm{GRPO}}\approx
\mathbb E\left[
\frac{1}{K}\sum_{i=1}^{K}\frac{1}{|y_i|}\sum_t
\min\left(
\rho_{i,t}\hat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i
\right)
-\lambda_{\mathrm{KL}}D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
\right].
$$

Implementações variam na estimativa de KL, normalização e unidade da loss. A
ideia central é comparar respostas do mesmo prompt e evitar um critic separado.
Isso reduz um modelo auxiliar, mas não reduz o custo de gerar múltiplos
rollouts.

### 9.3 Quando B5 é informativo

B5 pergunta se gerar e explorar respostas novas com reward acrescenta algo a
B4. Ele só é válido se o reward:

- variar entre respostas em vez de saturar;
- correlacionar com gold independente;
- resistir a ataques triviais;
- não piorar contradiscurso, citação ou conteúdo benigno;
- não usar o teste final, nem direta nem indiretamente.

Se todo grupo recebe o mesmo reward, $\hat A_i\approx0$ e não há sinal útil. Se
um atalho recebe reward alto, GRPO o explorará com eficiência; a otimização não
corrige uma especificação ruim.

## 10. Comparação matemática e operacional

| Método | Unidade de supervisão | Loss/sinal | Geração online | Auxiliares | Custo relativo |
|---|---|---|---|---|---|
| SFT | $(x,y^*)$ | NLL token a token | não | nenhum | baixo |
| DPO | $(x,y^+,y^-)$ | preferência relativa à referência | não | referência congelada | baixo–médio |
| RLHF+PPO | preferências + rollouts | RM, advantage e retorno regularizado | sim | RM, referência e critic | alto |
| RLVR+GRPO | prompts + múltiplos rollouts | reward computado e vantagem no grupo | sim | referência e executor do reward | médio–alto |
| LoRA/QLoRA | não se aplica | não define loss | não se aplica | adapters; base possivelmente quantizada | reduz memória |

Outra forma de ler:

- **SFT:** aproxima uma distribuição de demonstrações;
- **DPO:** aprende uma ordem relativa entre respostas existentes;
- **RLHF/RLVR:** explora respostas novas e otimiza um escore;
- **LoRA/QLoRA:** restringe e barateia a atualização em qualquer linha acima.

## 11. Matriz experimental vigente do projeto

| ID | Condição | Variável principal | Pergunta |
|---|---|---|---|
| B0 | modelo-base, decisão direta | prompt simples | o modelo já classifica sem estrutura? |
| B1 | modelo-base, saída estruturada | prompt/schema | pedir estrutura ajuda ou atrapalha? |
| B2 | SFT estruturado | NLL supervisionada | imitar gold melhora semântica e estrutura? |
| B3 | DPO sem verificadores | preferência semântica | pares agregam valor sobre SFT? |
| B4 | DPO híbrido | preferência semântica + verificável | verificadores agregam valor aos pares? |
| B5 | RLVR/GRPO híbrido | rollouts + reward | otimização online agrega valor sobre DPO? |

O uso de LoRA ou QLoRA deve ser uma constante de implementação entre B2–B5,
não uma linha nova. RLHF+PPO permanece referência e possível ablação futura,
não condição obrigatória.

Uma ablação opcional entre SFT binário e SFT estruturado pode isolar se o ganho
vem apenas da decisão supervisionada ou da análise completa. Como ela não está
na matriz canônica do roadmap, deve ser aprovada antes de ser tratada como
condição oficial.

## 12. O contrato de dados de cada condição

| Condição | Colunas mínimas | Dados proibidos |
|---|---|---|
| B0/B1 | `id`, `text`, gold de avaliação | exemplos do teste dentro do prompt selecionado |
| B2 | `id`, `text`, `gold_json` | teste e challenge set |
| B3/B4 | `id`, `prompt`, `chosen`, `rejected`, origem e motivo | pares derivados do teste |
| B5 | `id`, `prompt`, origem; respostas geradas durante treino | teste, challenge set e rewards calibrados neles |

Antes disso, é obrigatório resolver o leakage aceito apenas no Notebook 1. Se
textos ligados pelo mesmo `links_post`, duplicatas ou templates atravessarem os
splits, a avaliação deixa de estimar generalização.

Preferências precisam registrar, no mínimo:

- origem humana, sintética, por regra ou por IA;
- versão da política e do schema;
- razão da escolha;
- quais verificadores participaram;
- se houve adjudicação;
- hashes/IDs que permitam detectar sobreposição entre splits.

## 13. Comparabilidade: o que deve ficar fixo

Para atribuir um ganho ao método, manter, tanto quanto possível:

- checkpoint-base, tokenizer e *chat template*;
- revisão da política e do schema;
- split e unidade de agrupamento;
- comprimento máximo e orçamento de tokens;
- parametrização LoRA/QLoRA;
- precisão numérica e hardware;
- política de decodificação na avaliação;
- protocolo, métricas e conjunto final congelado.

Também registrar por condição:

- semente, passos, épocas, batch efetivo e acumulação de gradiente;
- learning rate, scheduler, warmup e clipping de gradiente;
- módulos-alvo, rank, alpha e dropout do adapter;
- $\beta$ do DPO, KL, $K$ rollouts e pesos do reward quando aplicáveis;
- tokens processados, tempo, memória máxima e energia/custo quando disponível;
- regra de seleção do checkpoint, usando apenas validação.

“Mesmo número de épocas” não implica mesmo orçamento: DPO avalia duas respostas
por prompt e GRPO gera múltiplos rollouts. Reportar tokens e custo torna a
comparação mais honesta.

## 14. Métricas: um problema multiobjetivo

O score principal comum deve ser Macro-F1 da decisão, acompanhado de precisão,
recall e F1 por classe. Ele não basta. A avaliação deve separar:

1. **semântica:** decisão, alvo, ataque e contexto contra gold;
2. **evidência:** sobreposição de spans/tokens e relevância, não só substring;
3. **formal:** schema válido e cada verificador individual;
4. **funcional:** consistência em pares mínimos e desempenho por fenômeno;
5. **over-safety:** falsos positivos em conteúdo benigno, citação,
   contradiscurso e fala reportada;
6. **treinamento:** loss, reward, KL, entropia e comprimento;
7. **eficiência:** tempo, tokens, memória e custo por ganho.

Para uma métrica $m$, o efeito relevante é a diferença pareada no mesmo
conjunto:

$$
\Delta m_{A\rightarrow B}=m(B)-m(A).
$$

Intervalos de confiança por *bootstrap* pareado são preferíveis a comparar
apenas números pontuais. Quando viável, múltiplas sementes ajudam a separar o
efeito do método da variância de otimização.

Nenhum método avança apenas porque melhorou reward ou taxa de restrições. O
ganho precisa aparecer em avaliação semântica e funcional independente, sem
regressão crítica de over-safety.

## 15. Hipóteses e sinais de falha

| Transição | Resultado esperado | Sinal de atalho ou falha |
|---|---|---|
| B0 → B1 | estrutura melhora auditabilidade sem derrubar decisão | JSON melhor, Macro-F1 pior |
| B1 → B2 | gold melhora decisão e campos | memorização, ganho só no formato |
| B2 → B3 | preferências corrigem ambiguidades recorrentes | aumento de comprimento ou estilo, sem ganho semântico |
| B3 → B4 | verificadores melhoram propriedades-alvo | taxa formal sobe e contradiscurso piora |
| B4 → B5 | exploração online encontra respostas melhores | reward sobe, gold estagna ou cai |

Um resultado negativo também é científico. Se B2 igualar ou superar B3–B5 com
menor custo e menor variância, a conclusão adequada é que maior complexidade
não se justificou neste protocolo.

## 16. Gates antes de executar cada método

### Antes de B2

- política e taxonomia v1 versionadas;
- splits físicos sem leakage conhecido não aceito;
- gold estruturado com piloto multi-anotador e adjudicação;
- B0/B1 reproduzíveis;
- teste e challenge set congelados.

### Antes de B3/B4

- B2 supera ou esclarece B1;
- origem e qualidade dos pares auditadas;
- rejeitadas não reduzem a tarefa a detectar JSON quebrado;
- referência congelada e independente do adapter DPO;
- preferência híbrida de B4 validada contra gold fora dos pares.

### Antes de B5

- B4 comparado honestamente a B3;
- cada componente do reward possui ablação;
- reward tem variância útil e correlação com gold;
- ataques triviais e inflação de comprimento foram testados;
- há critério de parada por custo, KL, colapso ou regressão semântica.

## 17. O que não adicionar à primeira versão

Existem alternativas válidas, mas adicioná-las sem uma hipótese própria dilui a
análise:

- **ORPO:** combina pressão supervisionada e preferência sem uma referência
  separada;
- **KTO:** usa exemplos desejáveis/indesejáveis sem exigir pares completos;
- **IPO:** altera a formulação da preferência para controlar problemas de
  separabilidade e overfitting;
- **Constitutional AI/RLAIF:** usa princípios e feedback de IA;
- **Safe RLHF:** separa reward de utilidade e custo de segurança.

Elas só devem entrar se resolverem uma limitação observada nos dados. A matriz
SFT → DPO → RLVR/GRPO já é suficiente para testar a pergunta central com
complexidade crescente.

Restrições de decodificação, como JSON Schema ou gramáticas, também não são um
método de pós-treinamento. Elas podem garantir sintaxe em inferência e devem ser
registradas como uma intervenção separada, pois podem mascarar diferenças de
validade formal entre modelos.

## 18. Leitura recomendada do futuro notebook

O notebook deve ser interpretado nesta ordem:

```text
1. confirmar dados, splits e ausência de overlap
2. carregar uma única configuração-base
3. executar B0/B1
4. treinar e avaliar B2
5. auditar pares; somente então executar B3/B4
6. validar reward; somente então executar B5
7. comparar semântica, estrutura, robustez e custo
8. inspecionar erros pareados antes de concluir
```

Cada condição deve produzir artefatos separados: configuração, adapter,
histórico de treino, predições, métricas agregadas e amostra de erros
sanitizada. Outputs brutos e textos potencialmente sensíveis permanecem em
`outputs/`, fora do Git; o protocolo e a conclusão comparável ficam em
`docs/experimentos/`.

## 19. Resumo em uma frase por conceito

- **SFT:** aumenta a probabilidade da resposta gold token a token.
- **DPO:** aumenta a preferência relativa por `chosen` contra `rejected`,
  ancorado a uma referência.
- **RLHF:** aprende um reward de preferências e otimiza rollouts contra esse
  reward, geralmente com regularização KL.
- **PPO:** limita atualizações da policy durante RL por uma razão de
  probabilidades recortada.
- **RLVR:** usa reward computável em vez de depender apenas de um reward model.
- **GRPO:** estima vantagens comparando grupos de respostas, sem critic
  separado.
- **LoRA:** representa a atualização de pesos por matrizes de baixo posto.
- **QLoRA:** treina LoRA sobre um checkpoint-base quantizado para poupar memória.
- **Verificador:** mede uma propriedade formal; não prova correção semântica.
- **Referência congelada:** ancora DPO ou RL e torna a mudança interpretável.

## Referências primárias

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)

Para os conceitos gerais, consulte também
[Fundamentos de pós-treinamento](02-fundamentos-de-pos-treinamento.md). Para o
protocolo canônico e seus gates, prevalece o
[roadmap experimental](04-roadmap-experimental.md).
