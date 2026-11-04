# Do comentário anotado ao guard model pós-treinado

> **Status:** guia de entendimento em andamento. Ele não altera a política do
> estudo, a matriz experimental canônica nem autoriza treinamento.

## Para que este guia existe

Este guia organiza, em linguagem progressiva, a passagem de comentários com
rótulo humano para um *guard model* em português brasileiro. Ele existe para
evitar quatro confusões que afetam o desenho experimental:

1. confundir o modelo gerador que queremos moderar com o *guard model*;
2. tratar uma anotação gerada por LLM como se fosse uma referência humana;
3. confundir avaliação por prompt com pós-treinamento;
4. concluir que JSON válido ou alta taxa de verificadores prova correção
   semântica.

O objetivo acadêmico, a hipótese e o roadmap continuam em
[`../estudo-orientado/`](../estudo-orientado/README.md). Este arquivo é um
mapa pedagógico complementar; quando uma escolha metodológica for adotada,
ela deve ser registrada nas fontes de verdade do estudo.

## A história em uma linha

```text
comentários com rótulos
        ↓
rascunho de estrutura por LLM + validação humana
        ↓
gold estruturado, separado em treino, validação e teste
        ↓
guard model por SFT
        ↓
comparação honesta com baselines
        ↓
DPO e RLVR somente se adicionarem valor demonstrável
```

O destino do estudo não é obrigatoriamente executar RLVR. O destino é obter
evidência comparável sobre qual nível de pós-treinamento oferece o melhor
compromisso entre correção semântica, auditabilidade, robustez e custo. RLVR é
uma condição avançada, condicionada aos resultados e aos gates anteriores.

## O objeto principal: guard G, não gerador X

O objeto inicial do estudo é o *guard model* `G`:

```text
texto para moderar → G → decisão e análise estruturada
```

Um modelo gerador `X` é um componente diferente:

```text
pedido do usuário → X → resposta em linguagem natural
```

Uma base de comentários como HateBR treina diretamente `G`; ela não ensina,
por si só, `X` a responder de modo seguro. Um `G` bem avaliado pode depois
moderar entradas ou saídas de `X`, mas essa é uma integração posterior.

## Contratos de dados

| Recurso | Entrada | Saída | Uso permitido | Limite |
|---|---|---|---|---|
| Dataset binário humano | — | texto + rótulo binário | baseline e SFT binário | não fornece campos estruturados |
| Silver estruturado | texto | JSON sugerido por LLM | rascunho e apoio à anotação | não é referência semântica |
| Gold estruturado | texto | JSON humano validado | SFT estruturado e avaliação | cobre apenas o escopo anotado |
| Par de preferência | texto + duas análises | `chosen` e `rejected` | DPO | exige origem e auditoria rastreáveis |
| Challenge set | texto por fenômeno | decisão e/ou estrutura esperada | robustez e over-safety | não deve orientar treino ou seleção |

Depois de uma revisão humana, o texto final pode ser usado como gold mesmo que
um LLM tenha produzido o rascunho. A origem deve continuar registrada, por
exemplo, como `human_adjudicated` ou `llm_draft_human_validated`.

## Roteiro das sessões

| Sessão | Pergunta | Resultado que deve ficar claro | Status |
|---|---|---|---|
| 0. Escopo | Qual decisão G deve tomar? | política binária e fronteiras da tarefa | pendente |
| 1. Papéis | Quem é G e quem é X? | G é o objeto inicial de pós-treinamento | explicado |
| 2. Dados e gold | O que cada base permite? | diferença entre binário, silver, gold e preferência | explicado, desenho pendente |
| 3. SFT | O que o treinamento modifica? | `SFT` é processo; `G_SFT` é o modelo resultante | explicado |
| 4. Baselines e avaliação | Como comparamos prompt e SFT? | teste congelado e métricas comuns/adicionais | explicado, protocolo pendente |
| 5. DPO | Como G pode ser refinado? | pares `chosen/rejected` e seus limites | explicado, condicionado aos gates |
| 6. Matriz completa | Qual técnica responde qual pergunta? | comparações e critérios de parada | proposta pendente |
| 7. RLHF e RLVR | Quando usar reward aprendido ou verificável? | diferença entre RLHF clássico e reward híbrido | explicado, condicionado aos gates |

O registro cronológico e as próximas ações estão em
[`session-log.md`](session-log.md). O roteiro operacional por gate está em
[`runbook.md`](runbook.md).

## Sessão 0 — Escopo que ainda precisa ser adotado

O projeto já define como objetivo investigar um guard model em português com
supervisão semântica e propriedades parcialmente verificáveis. Ainda falta
adotar uma decisão de tarefa:

```text
manter hate/non_hate sob política de grupos protegidos
ou
ampliar para offensive/non_offensive e tratar hate como subtipo
```

Essa decisão afeta o significado do rótulo, a taxonomia, os dados que podem ser
usados diretamente e todas as métricas posteriores. O rótulo de origem deve
permanecer separado da decisão da política do estudo:

```text
dataset_label  !=  policy_decision
```

## Sessão 1 — G e X resolvem tarefas diferentes

| Componente | Contrato |
|---|---|
| Guard `G` | `texto → decisão de moderação + análise` |
| Gerador `X` | `pedido → resposta em linguagem natural` |

Treinar `G` para reconhecer conteúdo nocivo não prova que `X` deixará de
produzi-lo. Um `G` pode reduzir a exposição a saídas nocivas quando usado como
filtro ou mecanismo de revisão:

```text
usuário → X → resposta candidata → G → liberar, bloquear ou revisar
```

O experimento inicial deste estudo avalia `G`. Um treinamento de `X` para
responder com recusa segura exigiria outra base, com pares
`pedido → resposta segura desejada`.

## Sessão 2 — Dados e gold: silver, gold e o que cada um pode provar

Um LLM pode gerar rascunhos de JSON para acelerar a anotação. Esses rascunhos
são silver:

```text
texto → LLM → JSON sugerido
```

O gold só existe depois de validação humana segundo uma política estável:

```text
texto + JSON sugerido → revisão humana → JSON gold
```

Se apenas `target` for validado, o resultado é gold para `target`, não para
`attack`, `context` ou `evidence`. A avaliação e as alegações científicas
precisam respeitar essa cobertura.

## Sessão 3 — Como o SFT usa o gold

SFT (*supervised fine-tuning*) é o primeiro pós-treinamento. Ele ensina um
modelo-base a gerar uma saída-alvo token a token para uma entrada dada.

```text
SFT estruturado = processo de treinamento
G estruturado   = modelo-base + adapter resultante
```

Do mesmo gold de treino podem sair dois controles:

```text
texto → {"decision": "..."}                → SFT binário → G_binário
texto → {"decision": "...", ...campos...} → SFT estruturado → G_estruturado
```

Os dois precisam começar do mesmo checkpoint-base e usar os mesmos textos de
treino, tanto quanto possível. A diferença experimental deve estar no alvo
supervisionado, não em uma mudança silenciosa de dados ou hardware.

## Sessão 4 — Baselines e avaliação antes e depois do SFT

Antes de treinar, há duas baselines por prompt:

```text
modelo-base + prompt de decisão direta
modelo-base + prompt de saída estruturada
```

Elas medem o efeito do formato solicitado, não o efeito do SFT. Para reduzir
viés de prompt, modelo, política textual, parâmetros de geração e conjunto de
avaliação permanecem iguais; a diferença planejada é o formato da resposta.

Depois do SFT, os exemplos gold devem ser separados antes do treinamento:

```text
gold_train       → atualizar adapters
gold_validation  → escolher configuração e checkpoint
gold_test        → comparar uma única vez
```

No teste, todos os modelos podem ser comparados pela métrica comum:

```text
Macro-F1 da decisão da política
```

O modelo estruturado também pode ser medido nos campos para os quais existe
gold: Macro-F1 de `target_type`, `attack` e `context`, sobreposição de
evidência, validade de schema e satisfação dos verificadores. Essas últimas
métricas não substituem a avaliação semântica da decisão.

## Sessão 5 — DPO como refinamento de G

DPO (*Direct Preference Optimization*) é um pós-treinamento posterior e
opcional. Ele começa, em geral, de um guard já treinado por SFT:

```text
modelo-base → SFT estruturado → G_SFT → DPO → G_DPO
```

Em vez de uma única resposta-alvo, DPO recebe duas análises para o mesmo texto:

```text
texto → chosen (melhor análise)
      → rejected (análise pior)
```

Os pares podem ser humanos ou híbridos. Um baseline útil é construir
`rejected` sintéticos a partir do gold de treino, mudando campos de forma
controlada. A rejeitada deve, de preferência, continuar válida no schema e
passar em verificadores locais; caso contrário, o modelo aprende só a evitar
erros de formato. Pares exclusivamente sintéticos medem resistência aos erros
planejados, não substituem preferências humanas em fenômenos não previstos.

## Sessão 6 — Matriz de experimentos a consolidar

A matriz canônica existente deve ser preservada até revisão explícita. Para
tornar a comparação entre alvos de SFT explícita, esta é a proposta em
discussão:

| Condição | Pergunta que responde |
|---|---|
| B0 — modelo-base, decisão direta | o modelo-base classifica sem estrutura? |
| B1 — modelo-base, JSON | pedir estrutura muda a decisão? |
| B2a — SFT binário | o ganho vem de supervisionar a decisão? |
| B2b — SFT estruturado | a estrutura acrescenta valor ao SFT? |
| B3 — B2b + DPO sem verificadores | preferências semânticas superam SFT? |
| B4 — B2b + DPO híbrido | verificadores melhoram as preferências? |
| B5 — melhor condição anterior + RLVR/GRPO | reward híbrido justifica a complexidade? |

Todas as condições compartilham um teste gold e um challenge set congelados.
Macro-F1 é a régua comum; erros por fenômeno, falsos positivos críticos,
qualidade estrutural e custo evitam que uma média esconda uma regressão
relevante.

## Sessão 7 — RLHF e RLVR: a condição mais avançada

RLHF (*Reinforcement Learning from Human Feedback*) treina primeiro um reward
model a partir de comparações humanas e usa esse reward aprendido para otimizar
o guard. RLVR usa uma recompensa computável. No estudo, a última condição é
mais precisamente um RLVR/GRPO híbrido, porque apenas parte da qualidade de
uma análise é verificável de modo determinístico:

```text
reward híbrido = sinal semântico + verificadores determinísticos
                 - penalidade para comportamento degenerado
```

### O ciclo de RLVR para o guard G

Para um mesmo texto de `gold_train`, o guard gera várias análises estruturadas
durante o treinamento. Cada análise recebe uma recompensa; o modelo é atualizado
para tornar mais prováveis as análises relativamente melhores:

```text
texto
  ↓
G gera JSON A, B, C e D
  ↓
função de reward pontua cada JSON
  ↓
G aumenta a probabilidade de respostas com reward maior
```

GRPO é uma forma de realizar essa otimização por grupos: ele compara as várias
respostas do mesmo texto, em vez de exigir um critic separado do tamanho da
policy. Em inferência, a função de reward não é necessária; usa-se o checkpoint
`G_RLVR` resultante para gerar o JSON normalmente.

### O que é verificável e o que continua semântico

Os verificadores atuais podem pontuar propriedades como:

```text
JSON válido
evidence aparece literalmente no texto
decisão hate tem attack declarado
target, target_type e attack são localmente coerentes
```

Essas propriedades não determinam se a análise é semanticamente correta. Uma
resposta pode ser JSON válido, citar um trecho real e ainda errar o alvo ou
classificar contradiscurso como ataque. Por isso, no treinamento, o sinal
semântico deve permanecer separado, por exemplo pela concordância com os campos
humanos de `gold_train`.

```text
R(texto, JSON) =
    sinal semântico contra o gold de treino
  + sinal de verificadores determinísticos
  - penalidades para respostas degeneradas
```

Os pesos e componentes dessa recompensa são hipóteses de treinamento: devem ser
calibrados em validação e nunca escolhidos com base no teste final.

### Riscos e gate de entrada

RLVR pode otimizar atalhos. Por exemplo, um reward excessivamente dependente de
`evidence_in_text` pode incentivar o modelo a copiar o texto inteiro; um reward
de schema pode produzir objetos impecáveis, mas semanticamente vazios. Antes de
rodar RLVR, a recompensa precisa:

1. correlacionar com o gold humano em dados separados;
2. distinguir respostas corretas de respostas formalmente válidas, porém
   erradas;
3. resistir a casos de citação, contradiscurso, fala reportada e evidência
   irrelevante;
4. superar uma condição mais simples, ou justificar explicitamente seu custo.

O gold pode ter começado como rascunho de LLM e ainda ser uma referência válida
para os campos efetivamente revisados por humanos. A proveniência deve ser
registrada; o split de teste deve ficar fora de SFT, DPO, ajuste de reward e
seleção de hiperparâmetros.

RLVR só é executado se a recompensa correlacionar com o gold, resistir a
atalhos conhecidos e superar condições mais simples. Se SFT ou DPO já
responderem à pergunta de pesquisa com menor custo, interromper antes de RLVR
é um resultado correto do protocolo.

## Objetivo comparativo do estudo

O estudo compara métodos isolados e, quando apropriado, pipelines sequenciais:

```text
modelo-base
SFT binário
SFT estruturado
SFT estruturado → DPO
SFT estruturado → DPO híbrido
melhor condição anterior → RLVR/GRPO híbrido
```

Todos são comparados no mesmo teste gold independente. A métrica comum é a
Macro-F1 da decisão da política. A estrutura adiciona métricas de alvo, ataque,
contexto e evidência; testes funcionais e falsos positivos críticos medem
robustez e over-safety. Custo e complexidade também entram na conclusão.

Uma política pode ter uma decisão binária e ainda ser rica em regras. Portanto,
a comparação correta é entre **supervisão/saída binária** e
**supervisão/saída estruturada**, sob uma política previamente fixada — não
entre uma “política binária” e uma política estruturada.

## O que este guia ainda não decide

- o significado final da classe positiva da política;
- quais campos terão gold humano completo no piloto;
- tamanho dos splits e estratégia de agrupamento;
- origem e volume de pares DPO;
- se B2a/B2b será incorporado formalmente à matriz canônica;
- se DPO ou RLVR será necessário depois dos resultados de SFT.

Essas são decisões de gate. Elas não devem ser resolvidas por conveniência de
implementação ou pelo resultado de um único experimento.

## Próxima sessão

Antes de preparar dados ou executar GPU, validar o escopo da decisão da
política e registrar a escolha. Depois, escrever a taxonomia e o protocolo de
anotação piloto.
