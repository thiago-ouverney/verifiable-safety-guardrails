
# Cronograma legado

> **Documento substituído.** O plano sem datas, a sequência vigente e os gates
> estão em [`PLANO_TECNICO_NOTEBOOKS.md`](../PLANO_TECNICO_NOTEBOOKS.md), na
> raiz do projeto. Esse arquivo é a fonte de verdade. O conteúdo abaixo é
> preservado apenas como registro histórico e não deve orientar novas tarefas.

## Acompanhamento

| Status | Entrega                     | Período     | Resultado                             |
| ------ | --------------------------- | ----------- | ------------------------------------- |
| - [x]  | 1. Exploração da HateBR     | 02/11–08/11 | Notebook 1 executado e tarefa definida |
| - [ ]  | 2. Schema e prompt          | 09/11–15/11 | Contrato estruturado validado         |
| - [ ]  | 3. Pipeline de inferência   | 16/11–22/11 | Execução piloto concluída             |
| - [ ]  | 4. Verificadores e métricas | 23/11–29/11 | Avaliação semântica e formal separada |
| - [ ]  | 5. Baseline completo        | 30/11–06/12 | Artefatos finais gerados              |
| - [ ]  | 6. Estabilização            | 07/12–13/12 | Pipeline reproduzível e documentado   |

## Entrega 1 — Exploração da HateBR

**Objetivo:** explorar `data/HateBR.csv` para a tarefa principal
`offensive/non_offensive` e criar, em memória, splits estratificados por ID de
80% treino, 10% calibração e 10% teste, usando seed 42.

**Validação da entrega:** o Notebook 1 executa em ordem, valida 7.000 IDs únicos
e distribui cada ID uma única vez em 5.600/700/700 exemplos, mantendo as classes
balanceadas. Não são gerados manifesto, perfil, datasets derivados ou resultados
de modelos. O split não agrupa `links_post`; o risco de leakage correspondente
é aceito nesta primeira versão e fica documentado.

## Entrega 2 — Schema e prompt

**Dependência:** Entrega 1.

**Objetivo:** definir e versionar o schema e o prompt para
`offensive/non_offensive`, além de validar a integração em uma amostra
estratificada de seis itens da HateBR com Qwen e GPT.

**Validação da entrega:** os dois provedores recebem a mesma amostra, respostas
e falhas ficam auditáveis e o relatório diferencia conformidade formal do gold
disponível somente para a decisão binária.

O contrato legado `hate/non_hate` foi substituído pela política v1 registrada
na decisão 0002.

## Entrega 3 — Pipeline de inferência

**Dependência:** Entrega 2.

**Objetivo:** executar a classificação em lote, preservar respostas brutas e estruturadas, registrar falhas e salvar os metadados do experimento.

**Validação da entrega:** uma execução piloto termina sem interrupção e gera um CSV rastreável, mesmo com respostas inválidas.

## Entrega 4 — Verificadores e métricas

**Dependência:** Entrega 3.

**Objetivo:** validar schema, evidência e coerência da análise; calcular Macro-F1, precisão, revocação, F1 por classe e matriz de confusão.

**Validação da entrega:** o JSON de métricas reporta separadamente correção semântica e conformidade formal.

## Entrega 5 — Baseline completo

**Dependência:** Entrega 4.

**Objetivo:** materializar e congelar dados e splits, além de política, schema,
prompt e configuração do modelo; executar o baseline completo.

**Validação da entrega:** geração do CSV de classificações, JSON de métricas, notebook de análise e registro do experimento.

## Entrega 6 — Estabilização e documentação

**Dependência:** Entrega 5.

**Objetivo:** analisar erros, corrigir o pipeline, repetir a execução final e documentar resultados, limitações e ameaças à validade.

**Validação da entrega:** o fluxo completo pode ser reproduzido da leitura da base até os artefatos locais e está pronto para servir como camada avaliativa do futuro framework de pós-treinamento.

> [!note] Fora do escopo deste cronograma
> SFT, DPO, RLVR/GRPO e atualização dos pesos do modelo ficam para o próximo ciclo.
