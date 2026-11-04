# Decisões e próximos passos

## Objetivo do estudo

Aplicar pós-treinamento a um modelo de fundação existente, como Qwen, para
obter um *guard model* em português. O estudo deve comparar supervisão binária,
supervisão estruturada e, se os sinais forem confiáveis, preferências ou
recompensas parcialmente verificáveis.

O entregável acadêmico é o modelo acompanhado de protocolo experimental,
resultados, análise de erros e limitações; não apenas o *checkpoint*.

## O que está pronto

- Pipeline de inferência com OpenAI, Ollama e Hugging Face.
- Schema `offensive/non_offensive` com decisão, alvo, tipo de alvo, ataque,
  contexto e evidência.
- Cinco verificadores determinísticos e métricas de classificação.
- `data/HateBR.csv`, com 7.000 textos, IDs únicos e classes balanceadas, como
  fonte direta do Notebook 1.
- Notebook 1 executado com outputs agregados seguros e split em memória
  validado em 5.600/700/700 exemplos.
- Notebook 2 implementado para executar GPT A, GPT B e Qwen inicial de forma
  independente segundo a decisão 0004.
- Notebook 3 implementado para medir conformidade, comparar os GPTs, executar o
  Qwen revisor e gerar o XLSX humano protegido.
- Notebook 4 implementado para validar hashes e decisões humanas antes de criar
  gold e split agrupado por `links_post`.
- Smoke controlado de seis linhas concluído; chamadas reais e revisão humana
  continuam pendentes.

## Decisão adotada para a Entrega 1

- A tarefa principal da HateBR é `offensive/non_offensive`.
- O Notebook 1 usa diretamente `data/HateBR.csv`, preserva os campos originais
  e deriva `gold_label` de `label_final`: 0 para `non_offensive` e 1 para
  `offensive`.
- O split é estratificado por ID, em duas chamadas de `train_test_split`, com
  proporção 80/10/10 e seed 42.
- Treino, calibração e teste existem somente em memória. O notebook não grava
  perfil, manifesto ou CSVs derivados.
- Não há agrupamento por `links_post`. O possível leakage entre conjuntos é uma
  limitação conhecida e aceita nesta primeira versão.
- Arquivos físicos e resultados de modelos pertencem a fases posteriores.

Esta decisão está registrada em
[Decisão 0001](../decisoes/0001-notebook-1-hatebr-split-simples.md).

## Migração do baseline

O código atual implementa `offensive/non_offensive` segundo a política v1. O
contrato anterior foi substituído; outputs e notebooks legados permanecem como
registros históricos e não são compatíveis com o pipeline migrado.

Concordância entre modelos não prova correção semântica. GPT A/B produzem acordo
ou conflito, nunca maioria; Qwen inicial e Qwen revisor são duas condições do
mesmo modelo. A HateBR fornece gold para a decisão binária, e somente a revisão
humana produz gold para os campos estruturados.

## Experimento mínimo

Partir sempre do mesmo *checkpoint* do Qwen:

1. **B0:** modelo original, sem treino;
2. **B1:** SFT simples, `texto → decisão`;
3. **B2:** SFT estruturado, `texto → decisão + estrutura`;
4. **B3:** preferência sem verificadores;
5. **B4:** preferência combinando sinal semântico e verificadores.

O SFT simples usa somente texto e decisão. O SFT estruturado usa também alvo,
ataque, contexto e evidência. Todos devem ser avaliados no mesmo teste
independente.

## Avaliação

- Decisão: Macro-F1, precisão e recall por classe.
- Estrutura: acerto de alvo, ataque e contexto; qualidade da evidência.
- Forma: validade do schema e taxa de satisfação dos verificadores.
- Robustez: citação, contradiscurso, ofensa sem alvo e conteúdo benigno com
  termos sensíveis.

Anotações do Qwen podem compor o treino, mas o teste final deve ser humano ou
adjudicado. Melhor formato sem melhora semântica não conta como ganho.

## Próximos passos

1. Executar GPT A, GPT B e Qwen inicial reais no Notebook 2.
2. Executar o Qwen revisor real e gerar o XLSX definitivo no Notebook 3.
3. Revisar todas as linhas e decidir se a cobertura será ampliada.
4. Materializar no Notebook 4 o gold humano e o split agrupado por
   `links_post` antes de treinamento ou avaliação comparável.
5. Criar um pequeno teste *gold* independente.
6. Gerar arquivos físicos e resultados de modelos somente nas fases previstas
   para inferência e avaliação.
7. Executar B0, B1 e B2 antes de implementar preferências ou RLVR.

## Questões para a orientação

1. Como a estrutura de hate speech deve conviver com a decisão principal de
   linguagem ofensiva?
2. Qual tamanho de amostra humana é viável para validação e teste?
3. B0–B4 são suficientes para o semestre ou RLVR precisa ser executado?
