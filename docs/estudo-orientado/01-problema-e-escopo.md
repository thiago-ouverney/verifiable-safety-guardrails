# Problema e escopo

## Contexto

Um *guard model* é um modelo que examina uma entrada, uma saída ou ambas e
aplica uma política de segurança. Neste estudo, ele deve analisar texto em
português brasileiro e produzir não apenas a decisão `offensive` ou
`non_offensive`, mas
também uma justificativa estruturada: alvo, tipo de alvo, tipo de ataque,
contexto e trecho de evidência.

Discurso de ódio é um domínio difícil porque a decisão depende de língua,
cultura, grupos protegidos, pragmática e contexto. Citar uma ofensa para
denunciá-la não equivale a atacar um grupo; contradizer uma generalização
odiosa não equivale a endossá-la. Ao mesmo tempo, parte da saída pode ser
verificada sem pedir a outro modelo que “julgue tudo”. Essa combinação motiva a
ideia de **segurança parcialmente verificável**.

## Problema, hipótese e perguntas

**Problema.** Como usar propriedades verificáveis da saída de um modelo para
melhorar seu alinhamento e sua auditabilidade sem confundir consistência formal
com acerto semântico?

**Hipótese de trabalho.** Um pós-treinamento que combine sinais semânticos com
restrições verificáveis pode aumentar a consistência estrutural e reduzir erros
específicos, desde que a recompensa não permita atalhos triviais e que a
qualidade semântica seja medida contra anotações independentes.

As perguntas de pesquisa são:

1. Quais propriedades da análise de discurso de ódio podem ser verificadas de
   modo determinístico e quais dependem de uma referência externa?
2. Uma saída estruturada melhora auditabilidade e desempenho em relação à
   classificação direta?
3. Preferências ou recompensas híbridas, que combinam supervisão semântica e
   verificadores, superam sinais exclusivamente semânticos?
4. Os ganhos se mantêm em contradiscurso, fala reportada, citações, linguagem
   implícita e pares mínimos, sem aumentar *over-safety*?
5. DPO e RLVR/GRPO oferecem ganhos que justifiquem sua complexidade em relação
   a *supervised fine-tuning* (SFT)?

O estudo terá sucesso se produzir: uma política operacional explícita; um
subconjunto *gold* reproduzível; baselines comparáveis; melhora em métricas de
classe e de campos estruturados; maior consistência nos testes funcionais; e
uma análise transparente de falsos positivos, *over-refusal* e possíveis
formas de exploração da recompensa. Satisfazer todos os verificadores, por si
só, não é critério de sucesso.

## Vocabulário canônico

- **Política de segurança:** regras operacionais que definem categorias,
  fronteiras e resposta esperada do guard model. Deve resolver, por exemplo,
  como tratar ataque direto, citação, fala reportada e contradiscurso.
- **Propriedade verificável:** condição cuja satisfação pode ser computada por
  um procedimento explícito e reproduzível. “O JSON segue o schema” é um
  exemplo; a propriedade pode ser útil sem ser suficiente.
- **Sinal semântico:** avaliação que exige interpretar significado ou contexto,
  obtida de anotação humana, rótulo *gold*, *reward model* ou
  *LLM-as-a-judge*. É mais expressiva, mas introduz erros e vieses da fonte.
- **Reward (recompensa):** valor usado para favorecer um comportamento durante
  otimização. Uma métrica de avaliação só se torna reward quando entra no
  objetivo de treinamento ou na construção de preferências.

Os conceitos de otimização são detalhados em
[Fundamentos de pós-treinamento](02-fundamentos-de-pos-treinamento.md), e a
classificação dos sinais em
[Dados, verificação e avaliação](03-dados-verificacao-e-avaliacao.md).

## A fronteira central

Há três níveis que não devem ser confundidos:

1. **Forma verificável.** O objeto é JSON válido, contém os campos obrigatórios
   e respeita os valores permitidos pelo schema.
2. **Relação verificável com a entrada.** A evidência aparece literalmente no
   texto; se a decisão é `hate`, um ataque foi informado; se não há alvo, o tipo
   do alvo é `none`.
3. **Correção semântica.** O alvo foi identificado corretamente? O trecho é
   ataque ou menção? O contexto é contradiscurso? A decisão final coincide com
   a política?

Os dois primeiros níveis podem ser testados de forma determinística no
baseline. O terceiro exige política e referência externa. Mesmo a “presença da
evidência” só prova que o trecho foi copiado da entrada, não que ele sustenta a
decisão. Portanto:

> Passar nos verificadores significa satisfazer condições formais conhecidas;
> não significa estar semanticamente correto.

Essa distinção orienta todo o desenho experimental. Na avaliação, métricas
formais serão relatadas separadamente das métricas contra o *gold*. Se os
verificadores forem usados como reward, o conjunto de teste e o *challenge set*
continuarão independentes para detectar otimização oportunista.

## Relação com o baseline atual

O pipeline existente implementa uma primeira prova de conceito: recebe texto,
solicita uma análise estruturada, executa cinco verificadores determinísticos e
calcula métricas. A base local tem seis exemplos sintéticos. Há ainda testes
manuais no notebook; neles, o Qwen acertou quatro de seis casos, mas classificou
como ódio um contradiscurso e uma fala reportada. As duas respostas puderam
satisfazer as restrições formais. Esse resultado pequeno não mede desempenho
geral, mas demonstra precisamente a lacuna que o estudo pretende investigar.

O baseline é, hoje, **observacional**: os verificadores avaliam as respostas,
mas não treinam o modelo. Transformá-los em preferência ou reward é uma etapa
posterior e condicionada aos gates do
[roadmap experimental](04-roadmap-experimental.md).

## Limites e ameaças à validade

O trabalho não alegará segurança totalmente determinística, cobertura completa
de discurso de ódio nem substituição do julgamento humano. Uma taxonomia sempre
terá casos limítrofes, e uma regra formal não resolve desacordo normativo.

As ameaças centrais são:

- **subjetividade cultural:** categorias e exemplos podem refletir apenas parte
  do português brasileiro e dos grupos afetados;
- **reward hacking:** o modelo pode aprender a satisfazer o verificador sem
  melhorar a análise, por exemplo copiando uma evidência irrelevante;
- **over-safety:** maior sensibilidade pode transformar menções, citações e
  críticas ao ódio em falsos positivos ou recusas desnecessárias;
- **leakage e baixa representatividade:** exemplos repetidos ou sintéticos
  podem inflar métricas e não transferir para texto real;
- **viés do avaliador:** anotações, reward models e LLMs juízes podem compartilhar
  os mesmos erros que o modelo avaliado.

Mitigações e testes associados aparecem nos documentos de
[dados e avaliação](03-dados-verificacao-e-avaliacao.md) e de
[roadmap](04-roadmap-experimental.md).
