# Decisão 0002 — contrato `offensive/non_offensive` v1

- **Data:** 2026-11-04
- **Status:** adotada

## Contexto

A HateBR fornece o rótulo principal `offensive/non_offensive`, mas o pipeline
observacional ainda usava `hate/non_hate`. Manter os dois contratos exigiria
seleção de tarefa e deixaria ambígua a interpretação das métricas.

## Decisão

O pipeline compartilhado passa a classificar linguagem ofensiva. A política v1
considera ofensivo o texto que contém termo ou expressão com conotação
pejorativa contra pessoa, instituição ou grupo, de forma explícita ou
implícita, conforme a definição da HateBR.

O schema preserva os campos e enums já existentes para alvo, tipo de alvo,
ataque e contexto. A decisão passa a aceitar somente `offensive` e
`non_offensive`. Uma saída `offensive` deve conter evidência literal não vazia;
uma saída `non_offensive` deve usar `evidence=""`.

O contrato anterior é substituído, sem um modo de compatibilidade. O Notebook 2
usa uma amostra estratificada de seis comentários da HateBR para validar o
mesmo fluxo com Qwen via Ollama e GPT via OpenAI. Somente a decisão binária tem
gold humano nessa amostra; os demais campos permanecem alegações do modelo.

## Alternativas consideradas

- manter `hate/non_hate` e `offensive/non_offensive` simultaneamente;
- reduzir o schema à decisão e à evidência;
- validar apenas casos sintéticos em vez de uma amostra real da HateBR.

As alternativas foram rejeitadas para manter uma única tarefa canônica e
reutilizar o contrato estruturado já conhecido sem criar uma arquitetura
multi-tarefa.

## Consequências

Outputs e notebooks legados deixam de ser compatíveis com o pipeline atual. Os
verificadores passam a medir consistência da evidência, presença de ataque em
decisões ofensivas e ausência de ataque direto em decisões não ofensivas.

O smoke test não valida semanticamente alvo, ataque, contexto ou evidência e
não deve ser reportado como benchmark. Essa validação depende de gold
estruturado independente.

## Referências afetadas

- `src/schemas.py`, `src/classify.py`, `src/verifiers.py` e `src/evaluate.py`
- `notebooks/entrega_2_schema_prompt.ipynb`
- `docs/estudo-orientado/00-estado-atual.md`
- `docs/estudo-orientado/04-roadmap-experimental.md`

## Referência metodológica

- Vargas et al., “Context-aware and expert data resources for Brazilian
  Portuguese hate speech detection”, seção *Offensive language definition*:
  <https://doi.org/10.1017/nlp.2024.18>.
