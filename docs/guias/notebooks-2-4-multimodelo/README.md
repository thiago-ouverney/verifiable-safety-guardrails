# Executar e validar os Notebooks 2–4

## Objetivo

Executar duas propostas GPT e uma proposta Qwen independentes, revisar os dois
candidatos GPT manualmente, preencher o XLSX humano e só então materializar
gold estruturado e splits agrupados.

## Preparação

1. Na raiz do repositório, execute `make setup`.
2. Garanta que o Ollama esteja acessível e que o modelo configurado exista. Com
   o Makefile atual, uma opção é:

   ```bash
   make ollama-start
   make ollama-pull OLLAMA_MODEL=qwen3:4b
   ```

3. Preencha `.env` com a chave da OpenAI, dois IDs exatos e diferentes de GPT e
   o mesmo ID Qwen que existe no Ollama:

   ```dotenv
   OPENAI_API_KEY=...
   OPENAI_MODEL_A=<id-exato-do-gpt-a>
   OPENAI_MODEL_B=<id-exato-do-gpt-b>
   QWEN_MODEL=qwen3:4b
   OLLAMA_HOST=http://127.0.0.1:11435

   NOTEBOOK_2_SAMPLE_SIZE=80
   NOTEBOOK_2_USE_FROZEN_SPLITS=true
   ANNOTATION_RUN_ID=pilot_080

   RUN_NOTEBOOK_2_GPT_A=true
   RUN_NOTEBOOK_2_GPT_B=true
   RUN_NOTEBOOK_2_QWEN=true
   ```

4. Abra os notebooks com o kernel `.venv/bin/python` e reinicie o kernel se
   tiver alterado `.env` depois de abri-los.

## Execução

### 1. Notebook 2

Execute todas as células de
`notebooks/entrega_2_schema_prompt.ipynb`. O gate final deve informar que as
três rotas estão completas.

Confira:

- 80 linhas nos três CSVs da pasta `outputs/notebook_02/pilot_080/`;
- os mesmos IDs, textos e `gold` nos três arquivos;
- modelos distintos em `gpt_a_annotations.csv` e `gpt_b_annotations.csv`;
- `decision_matches_gold=true` nas respostas válidas;
- erros preservados na coluna `error`, sem interrupção do lote.

### 2. Notebook 3

Execute todas as células de
`notebooks/entrega_3_pacote_revisao_piloto.ipynb`. O notebook não chama nenhum
modelo: ele apresenta candidatos GPT A/B anônimos, em ordem determinada pelo
ID, e preserva `qwen_initial` apenas como diagnóstico e proveniência.

Abra `outputs/notebook_03/<run_id>/human_review_pilot_v3.xlsx` e confirme as abas
`Review`, `Instructions`, `Summary` e `Provenance`. Na aba `Review`, edite apenas
as colunas amarelas:

- `approved`: use `human_ok=TRUE`, escolha `candidate_a` ou `candidate_b` e
  deixe a correção humana vazia;
- `corrected`: use `human_ok=FALSE`, escolha `human_synthesis` e preencha os
  campos `human_*` estruturados;
- `rejected`: use `human_ok=FALSE` e escolha `none`; a linha não criará gold;
- nenhuma linha pode permanecer `pending`.

Salve o mesmo arquivo. Não renomeie abas, não altere IDs, hashes ou colunas
azuis.

### 3. Notebook 4

Execute todas as células de
`notebooks/entrega_4_consolidacao_gold.ipynb`. Se houver `pending`, alteração de
coluna imutável ou resolução inválida, o notebook bloqueia a materialização.

Com o gate aberto, valide que:

- `outputs/notebook_04/pilot_080/human_review_validated.csv` cobre todas as
  linhas do XLSX;
- `outputs/notebook_04/pilot_080/structured_gold_reviewed_v3.csv` contém
  somente `approved`/`corrected`;
- os três CSVs binários recompõem as 7.000 linhas;
- nenhum `links_post` aparece em mais de um split;
- `dataset_manifest_v1.json` registra contagens e hashes.

## Validação estática

Sem executar chamadas de modelo, confira o código compartilhado com:

```bash
.venv/bin/ruff check \
  src/classify.py src/schemas.py src/review.py \
  src/review_workbook.py src/curation.py
```

## Resultado esperado

O Notebook 2 produz três propostas rastreáveis; o Notebook 3 produz candidatos
GPT anônimos e um XLSX humano protegido sem executar modelos; o Notebook 4
aceita apenas um retorno humano completo e íntegro antes de criar gold e splits.

## Limitações

- A rodada de 80 linhas é um piloto metodológico, não cobertura suficiente para
  treino estruturado definitivo.
- O workbook presente após o smoke controlado do desenvolvimento usa respostas
  fixture e deve ser sobrescrito pela execução real.
- As chamadas GPT podem gerar custo e enviam os seis textos à OpenAI.
- Qwen inicial é um diagnóstico independente e não participa da resolução do
  gold.
- O agrupamento por `links_post` impede leakage, mas os tamanhos podem se afastar
  de 80/10/10 porque grupos inteiros não são divididos.
- Textos e respostas permanecem em `outputs/`, fora do Git, e podem ser
  sensíveis.
