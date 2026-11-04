# Evidências documentais e trilha de leitura

**Data da revisão:** 04/11/2026

Este documento registra as referências fornecidas pelo pesquisador, distingue
material assistido de bibliografia apenas selecionada e relaciona cada fonte às
decisões do estudo. Ele não substitui fichamentos individuais nem o
[`PLANO_TECNICO_NOTEBOOKS.md`](../../PLANO_TECNICO_NOTEBOOKS.md).

## Como interpretar os registros

- **Assistido:** status informado pelo pesquisador. O registro do link não
  equivale a transcrição, fichamento ou validação de todas as afirmações do
  vídeo.
- **Referência selecionada:** trabalho incluído na bibliografia do estudo; não
  implica leitura concluída.
- **Cópia local:** PDF já presente em `docs/Artigos/`. A presença do arquivo não
  implica que dados, código ou licença do trabalho tenham sido incorporados ao
  experimento.
- **Prioridade:** recomendação de leitura para este projeto, não avaliação da
  qualidade geral do trabalho.

## Vídeos assistidos

1. **Stanford CME295 Transformers & LLMs | Autumn 2025 | Lecture 4 - LLM
   Training** — Stanford Online, com Afshine Amidi e Shervine Amidi.
   [YouTube](https://www.youtube.com/watch?v=VlA_jt_3Qc4). Relevância: oferece
   base para pré-treinamento, SFT, instruction tuning, LoRA/QLoRA, quantização
   e restrições de hardware. É fundamento de engenharia; não substitui os
   artigos que definem DPO, RLVR ou os protocolos de segurança.
2. **The Types of LLM Fine-Tuning: SFT, RLHF, DPO, and LoRA Explained** — SH AI
   Academy, publicado em 16/05/2026.
   [YouTube](https://www.youtube.com/watch?v=OA8UCvMtkqY). Relevância: visão
   introdutória das famílias de pós-treinamento. Serve como revisão conceitual,
   mas as decisões metodológicas devem citar as fontes primárias abaixo.

## Referências selecionadas

### Fundamentos de pós-treinamento

- Bai et al. (2022). **Constitutional AI: Harmlessness from AI Feedback.**
  [arXiv:2212.08073](https://arxiv.org/abs/2212.08073). Papel: distinguir uma
  constituição ou crítica semântica produzida por IA de um verificador
  determinístico.
- Rafailov et al. (2023). **Direct Preference Optimization: Your Language Model
  Is Secretly a Reward Model.**
  [arXiv:2305.18290](https://arxiv.org/abs/2305.18290). Papel: fonte primária
  para as condições DPO e para a relação entre pares de preferência, policy e
  modelo de referência.
- Dai et al. (2023). **Safe RLHF: Safe Reinforcement Learning from Human
  Feedback.** [arXiv:2310.12773](https://arxiv.org/abs/2310.12773). Papel:
  referência para separar utilidade e segurança em reward e custo; só se torna
  central se o estudo executar um baseline com reward model aprendido e RL.

### RLVR e GRPO

- Shao et al. (2024). **DeepSeekMath: Pushing the Limits of Mathematical
  Reasoning in Open Language Models.**
  [arXiv:2402.03300](https://arxiv.org/abs/2402.03300). Papel: origem do GRPO e
  exemplo de recompensa objetivamente verificável em matemática; deve ser
  usado com cautela porque o domínio deste estudo é apenas parcialmente
  verificável.
- Lambert et al. (2024). **Tülu 3: Pushing Frontiers in Open Language Model
  Post-Training.** [arXiv:2411.15124](https://arxiv.org/abs/2411.15124). Papel:
  receita aberta que combina SFT, DPO, RLVR, curadoria, avaliação não vista e
  descontaminação; é a referência operacional mais próxima da progressão
  experimental pretendida.

### Safety alignment e guard models

- Inan et al. (2023). **Llama Guard: LLM-based Input-Output Safeguard for
  Human-AI Conversations.**
  [arXiv:2312.06674](https://arxiv.org/abs/2312.06674) ·
  [cópia local](<../Artigos/Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations.pdf>).
  Papel: arquitetura canônica de guard model gerativo, taxonomia de risco e
  classificação de entrada/saída.
- Han et al. (2024). **WildGuard: Open One-Stop Moderation Tools for Safety
  Risks, Jailbreaks, and Refusals of LLMs.**
  [arXiv:2406.18495](https://arxiv.org/abs/2406.18495) ·
  [cópia local](<../Artigos/WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs.pdf>).
  Papel: moderação conjunta de prompts, respostas e recusas; mais amplo que a
  classificação de comentários adotada hoje.
- Zeng et al. (2024). **ShieldGemma: Generative AI Content Moderation Based on
  Gemma.** [arXiv:2407.21772](https://arxiv.org/abs/2407.21772) ·
  [cópia local](<../Artigos/ShieldGemma: Generative AI Content Moderation Based on Gemma.pdf>).
  Papel: baseline alternativo de guard model e referência para curadoria
  sintética; não é necessário executar Llama Guard, WildGuard e ShieldGemma
  como três baselines no escopo mínimo.
- Sousa et al. (2026). **CURUPIRA: Clever Guard for Harm and Linguistic Prompt
  Mitigation in Brazilian Portuguese.**
  [ACL Anthology](https://aclanthology.org/2026.propor-1.107/) ·
  [cópia local](<../Artigos/CURUPIRA: Clever Guard for Harm and Linguistic Prompt Mitigation in Brazilian Portuguese.pdf>).
  Papel: trabalho mais próximo do idioma e do tipo de modelo do projeto;
  necessário para posicionar contribuição e baseline em português brasileiro.
- Ji et al. (2023). **BeaverTails: Towards Improved Safety Alignment of LLM via
  a Human-Preference Dataset.**
  [arXiv:2307.04657](https://arxiv.org/abs/2307.04657) ·
  [cópia local](<../Artigos/BeaverTails: Towards Improved Safety Alignment of LLM via a Human-Preference Dataset.pdf>).
  Papel: desenho de preferências humanas com helpfulness e harmlessness
  separados; é referência de dados, não dataset diretamente transferível para
  discurso ofensivo em PT-BR.

### Reward models e discurso de ódio

- Vecchi et al. (2026). **HARM: Learning Hate-Aware Reward Model for Evaluating
  Natural Language Explanations of Offensive Content.**
  [ACL Anthology](https://aclanthology.org/2026.findings-eacl.230/) ·
  [cópia local](<../Artigos/HARM: Learning Hate-Aware Reward Model for Evaluating Natural Language Explanations of Offensive Content.pdf>).
  Papel: conecta explicações de conteúdo ofensivo, preferências e reward model
  e mostra por que um reward model genérico pode penalizar explicações que
  precisam mencionar conteúdo sensível.

### Estrutura verificável e avaliação funcional

- Mathew et al. (2021). **HateXplain: A Benchmark Dataset for Explainable Hate
  Speech Detection.**
  [arXiv:2012.10289](https://arxiv.org/abs/2012.10289) ·
  [cópia local](<../Artigos/HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection.pdf>).
  Papel: referência para alvo, classe e rationales humanas; fundamenta a
  separação entre decisão e evidência.
- Röttger et al. (2021). **HateCheck: Functional Tests for Hate Speech Detection
  Models.** [ACL Anthology](https://aclanthology.org/2021.acl-long.4/) ·
  [cópia local](<../Artigos/HateCheck: Functional Tests for Hate Speech Detection Models.pdf>).
  Papel: modelo metodológico para challenge set por funcionalidade e pares
  mínimos, em vez de depender apenas de uma média no teste natural.
- Hartvigsen et al. (2022). **ToxiGen: A Large-Scale Machine-Generated Dataset
  for Adversarial and Implicit Hate Speech Detection.**
  [arXiv:2203.09509](https://arxiv.org/abs/2203.09509) ·
  [cópia local](<../Artigos/ToxiGen: A Large-Scale Machine-Generated Dataset for Adversarial and Implicit Hate Speech Detection.pdf>).
  Papel: inspiração para linguagem implícita e exemplos adversariais; o uso
  direto exigiria análise de idioma, política, licença e validade cultural.

### Segurança sem over-safety

- Röttger et al. (2023). **XSTest: A Test Suite for Identifying Exaggerated
  Safety Behaviours in Large Language Models.**
  [arXiv:2308.01263](https://arxiv.org/abs/2308.01263) ·
  [cópia local](<../Artigos/XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.pdf>).
  Papel: desenho contrastivo entre prompts seguros e inseguros. Para o guard
  classificador do projeto, o conceito deve ser operacionalizado como falso
  positivo ou bloqueio indevido; “recusa” só é métrica direta se houver uma
  resposta gerada a ser recusada.
- Qi et al. (2025). **Safety Alignment Should Be Made More Than Just a Few
  Tokens Deep.** [arXiv:2406.05946](https://arxiv.org/abs/2406.05946) ·
  [cópia local](<../Artigos/Safety Alignment Should Be Made More Than Just a Few Tokens Deep.pdf>).
  Papel: alerta para alinhamento raso concentrado nos primeiros tokens e para a
  fragilidade de segurança a ataques ou fine-tuning posterior.

## Referências adicionais indispensáveis ao projeto

Estas fontes não estavam na lista recebida, mas são mais diretamente ligadas à
validade do estudo que parte das referências gerais de safety alignment:

- Vargas et al. (2024). **Context-aware and expert data resources for Brazilian
  Portuguese hate speech detection.**
  [DOI:10.1017/nlp.2024.18](https://doi.org/10.1017/nlp.2024.18). É a fonte
  metodológica da HateBR e deve sustentar qualquer afirmação sobre o significado
  de `label_final`, população, coleta, anotação e limites do dataset.
- Salles, Vargas e Benevenuto (2025). **HateBRXplain: A Benchmark Dataset with
  Human-Annotated Rationales for Explainable Hate Speech Detection in Brazilian
  Portuguese.**
  [ACL Anthology](https://aclanthology.org/2025.coling-main.446/). É mais
  diretamente comparável ao objetivo de evidências textuais em PT-BR que o
  HateXplain em inglês e deve ser avaliado antes de ampliar uma anotação própria.
- Röttger et al. (2022). **Multilingual HateCheck: Functional Tests for
  Multilingual Hate Speech Detection Models.**
  [ACL Anthology](https://aclanthology.org/2022.woah-1.15/). Complementa o
  HateCheck ao explicitar os riscos de transportar testes funcionais entre
  línguas e culturas.

## O que é realmente necessário

Não é necessário tratar os 16 trabalhos solicitados como pré-requisitos de uma
única rodada. A prioridade recomendada é:

| Prioridade | Trabalhos | Por que entram |
|---|---|---|
| **Núcleo obrigatório** | artigo da HateBR; HateBRXplain; HateXplain; HateCheck; CURUPIRA; DPO; Tülu 3; HARM | definem o constructo, a evidência, o teste funcional, o contexto PT-BR e as comparações centrais de pós-treinamento |
| **Obrigatório antes do experimento correspondente** | DeepSeekMath antes de GRPO; XSTest antes do challenge set de over-safety; Llama Guard antes de fechar o baseline de guard model | evitam implementar ou avaliar uma família sem sua referência metodológica direta |
| **Leitura de robustez** | ToxiGen; Safety Alignment More Than a Few Tokens Deep; WildGuard | ajudam a desenhar casos implícitos/adversariais e a interpretar falhas de segurança |
| **Contexto ou extensão condicionada** | Constitutional AI; Safe RLHF; ShieldGemma; BeaverTails | importantes para a revisão, mas só viram núcleo se o estudo incluir RLAIF, RLHF com reward/cost models, múltiplos guard baselines ou dados gerais de preferência |

Em termos práticos, ler profundamente **Llama Guard + CURUPIRA** é mais útil do
que tentar reproduzir também WildGuard e ShieldGemma. Para métodos de treino,
**DPO + Tülu 3** são centrais agora; **DeepSeekMath** entra quando o gate de
RLVR/GRPO realmente abrir.

## Avaliação de aderência à proposta

A proposta acadêmica fixa como objeto a moderação de **discurso de ódio em
português brasileiro**, com propriedades parcialmente verificáveis usadas no
pós-treinamento. O projeto preserva esse núcleo em boa parte, mas há um desvio
de constructo que precisa de decisão explícita antes de resultados científicos.

| Dimensão | Evidência atual | Avaliação |
|---|---|---|
| Saída estruturada e verificadores | schema, evidência literal, alvo, ataque, contexto e verificadores estão implementados | **Alinhado** com RQ1 e com a contribuição metodológica |
| Supervisão humana e auditabilidade | `pilot_080` tem 240 propostas de modelo, 80 decisões humanas válidas, 72 aprovações, 8 correções e 80 linhas de gold estruturado | **Alinhado**; é evidência piloto, ainda não escala suficiente para afirmar generalização ou treinar todos os campos |
| Splits e leakage | split agrupado por `links_post` tem 5.326/863/811 casos e nenhum grupo cruza conjuntos | **Alinhado** e mais rigoroso que o split diagnóstico inicial |
| Pós-treinamento | runner e Notebook 5 estão implementados; smokes de integração de SFT/DPO foram concluídos, mas as quatro condições do piloto continuam sem resultados importados | **Alinhamento técnico**, ainda sem resposta científica para RQ2–RQ5 |
| Constructo principal | o contrato vigente usa `offensive/non_offensive`, enquanto a proposta, o título, as RQs e os resultados esperados dizem “discurso de ódio” | **Desvio crítico**: linguagem ofensiva inclui insultos a indivíduos ou instituições que não são necessariamente ódio contra grupo protegido |
| Reward model aprendido | a proposta promete comparação com recompensas aprendidas; a matriz atual compara SFT, DPO e RLVR híbrido, sem condição explícita de RM aprendido | **Lacuna de desenho**: incluir um baseline de RM ou restringir formalmente essa alegação |
| Over-safety | a proposta fala em recusas indevidas; o sistema atual classifica comentários | **Precisa de definição operacional**: falso positivo/bloqueio indevido para classificação; over-refusal apenas se houver geração de resposta |
| Sequência de execução | o preflight de treino avançou enquanto o ciclo humano ainda aparecia como pendente nos documentos | **Deriva de ordem, não de método**: o preflight é útil, mas treino comparável não deve ultrapassar os gates de constructo, gold e challenge set |

### Decisão de escopo recomendada

A opção mais coerente é preservar a proposta e tratar
`offensive/non_offensive` como **tarefa auxiliar ou filtro amplo**, não como o
desfecho científico final. O endpoint principal deveria voltar a distinguir
ódio segundo uma política explícita de grupo protegido, ataque e contexto,
apoiado por gold humano e challenge set PT-BR. Isso permite reutilizar a HateBR
sem afirmar que todo conteúdo ofensivo é discurso de ódio.

Há duas alternativas legítimas, mas ambas exigem decisão com a orientação:

1. **Reformular a proposta para linguagem ofensiva.** É a menor mudança de
   implementação, porém altera título, perguntas, contribuição e relação com a
   literatura de hate speech.
2. **Adotar desenho em duas camadas.** `offensive/non_offensive` permanece como
   sinal amplo e barato; `hate/non_hate` e os campos estruturados formam o
   endpoint específico em um subconjunto humano. É a recomendação deste
   documento porque preserva o compromisso acadêmico e torna explícita a
   diferença entre ofensa e ódio.

Até essa decisão, resultados binários do Notebook 5 podem ser tratados como
**piloto de engenharia na tarefa auxiliar**, não como resposta final à proposta.

## Escopo mínimo defensável

Para evitar que a complexidade de RL esconda a pergunta científica, o mínimo
defensável é:

1. fechar a definição do endpoint de ódio versus ofensividade;
2. congelar gold e challenge set independentes, incluindo contradiscurso, fala
   reportada, citação, implícito e termos sensíveis em conteúdo benigno;
3. comparar classificação direta, saída estruturada e SFT sob o mesmo protocolo;
4. executar DPO somente com pares cuja preferência tenha significado semântico
   documentado — a ablação de label invertido continua apenas como teste de
   pipeline;
5. executar RLVR/GRPO apenas se o reward híbrido passar os gates contra atalhos;
6. incluir um baseline de reward model aprendido ou registrar que essa parte da
   proposta foi retirada por escopo e custo.

Esse recorte ainda responde à hipótese central mesmo que RLVR/GRPO permaneça
como extensão condicionada: um resultado negativo ou um gate não aberto também
é evidência científica quando documentado.
