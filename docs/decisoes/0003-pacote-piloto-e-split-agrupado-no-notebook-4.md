# Decisão 0003 — pacote piloto e split agrupado no Notebook 4

- **Data:** 2026-11-04
- **Status:** substituída pela decisão 0004

## Contexto

O plano técnico passou a exigir manifesto agrupado no Notebook 1, duas
propostas GPT, triagem adicional por Qwen e revisão humana das 7.000 linhas
antes de validar a taxonomia. Isso divergia das decisões 0001 e 0002 e
bloqueava o avanço apesar de o fluxo Qwen/GPT já funcionar em uma amostra.

Esta decisão foi válida para estabelecer o primeiro pacote piloto, mas deixou
de reger os Notebooks 2–4 quando a decisão 0004 restaurou a anotação com dois
GPTs, a passagem inicial e revisora do Qwen e a interface XLSX humana.

O split simples do Notebook 1 também não é adequado para avaliação final:
exemplos ligados pelo mesmo `links_post` podem atravessar os conjuntos. Esse
risco importa antes de treinamento e comparação, mas não impede montar e
revisar propostas de anotação.

## Decisão

1. O schema executável é `ptbr-offensive-structured-v1`, definido em
   `src/schemas.py`. O plano não mantém um segundo schema concorrente.
2. O Notebook 2 permanece como smoke test com Qwen e um GPT.
3. O Notebook 3 não chama modelos. Ele combina as duas propostas existentes,
   calcula concordância exata por campo e gera um CSV piloto com colunas
   humanas vazias.
4. A revisão humana começa pelo piloto. Ampliar a cobertura, inclusive até
   7.000 linhas, exige uma decisão posterior baseada na utilidade da taxonomia
   e no esforço observado.
5. O split do Notebook 1 permanece exploratório. O split experimental
   definitivo é agrupado por `links_post`, materializado no Notebook 4 e
   congelado antes de qualquer treinamento ou avaliação comparável.

## Alternativas consideradas

- implementar imediatamente todo o fluxo de duas propostas GPT e triagem Qwen;
- exigir revisão humana das 7.000 linhas antes do piloto;
- congelar no Notebook 1 o split simples por ID;
- impedir o Notebook 3 até existir um split agrupado definitivo.

As alternativas foram rejeitadas por anteciparem custo e infraestrutura antes
da validação do contrato humano, ou por aceitarem leakage no protocolo final.

## Consequências

- N1 e N2 permanecem válidos dentro de seus escopos exploratórios.
- O próximo gate é a revisão humana do pacote piloto do Notebook 3.
- O pacote registra propostas, respostas brutas, erros, versões e discordâncias
  sem escolher automaticamente um vencedor.
- A quantidade de gold estruturado é reportada pela cobertura realmente
  revisada; piloto não é descrito como base completa.
- Baselines binários podem usar a HateBR completa depois do split agrupado.
- Condições estruturadas permanecem bloqueadas se a cobertura humana for
  insuficiente.

## Referências afetadas

- `PLANO_TECNICO_NOTEBOOKS.md`
- `notebooks/entrega_3_pacote_revisao_piloto.ipynb`
- `src/schemas.py` e `src/classify.py`
- `docs/estudo-orientado/00-estado-atual.md`
- `docs/estudo-orientado/04-roadmap-experimental.md`
- `docs/estudo-orientado/05-decisoes-e-proximos-passos.md`
