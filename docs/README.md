# Documentação do projeto

> **Objetivo:** orientar a próxima ação sem duplicar o contrato do código, a
> metodologia do estudo ou os procedimentos operacionais.

## Escolha o que você quer fazer

- **Consultar ou alterar o plano técnico dos notebooks** — use o
  [plano técnico canônico](../PLANO_TECNICO_NOTEBOOKS.md), mantido na raiz do
  projeto e espelhado no Google Docs.
- **Entender o objetivo, o estado e os gates do estudo** — comece pelo
  [estado atual](estudo-orientado/00-estado-atual.md) e pelo
  [roadmap experimental](estudo-orientado/04-roadmap-experimental.md).
- **Ver rapidamente o que já foi feito e o que ainda falta** — use as
  [10 visões do experimento](estudo-orientado/07-visoes-experimentais.md).
- **Entender o problema de pesquisa e o desenho metodológico** — leia o
  [estudo orientado](estudo-orientado/README.md).
- **Consultar vídeos, artigos e a análise de aderência à proposta** — use as
  [evidências documentais e a trilha de leitura](estudo-orientado/08-evidencias-documentais-e-leituras.md).
- **Aprender o fluxo de anotação, SFT e pós-treinamento passo a passo** — siga
  o [guia do guard model pós-treinado](guia-guard-post-treinamento/README.md).
- **Entender a matemática e a aplicação do futuro notebook de
  pós-treinamento** — leia o
  [guia da etapa 4](estudo-orientado/06-notebook-4-matematica-e-aplicacao.md).
- **Executar ou inspecionar o baseline observacional** — siga o
  [runbook do baseline](guias/executar-baseline-observacional.md).
- **Preparar a VM para smokes de SFT e DPO** — siga o
  [runbook da VM de treinamento](guias/preparar-vm-sft-dpo/README.md).
- **Executar a Entrega 1 — exploração da HateBR** — acompanhe a
  [implementação guiada do Notebook 1](guias/entrega-1-dados-politica/README.md).
- **Validar schema e prompt com dois GPTs e Qwen** — execute o
  [Notebook 2](../notebooks/entrega_2_schema_prompt.ipynb), após preparar o
  túnel SSH e o `.env` descritos na abertura.
- **Gerar o XLSX de revisão humana** — execute o
  [Notebook 3](../notebooks/entrega_3_pacote_revisao_piloto.ipynb) depois que
  as três saídas independentes do Notebook 2 estiverem completas.
- **Executar e testar o fluxo 2–4** — siga o
  [runbook multimodelo](guias/notebooks-2-4-multimodelo/README.md), incluindo
  configuração, gates, validações e limitações.
- **Executar o fluxo híbrido do Notebook 5** — abra o
  [notebook de pós-treinamento](../notebooks/05_pos_treinamento_modelos_abertos.ipynb):
  ele mostra os comandos externos, importa os artefatos da VM e analisa
  `calibration` sem acessar `test`.
- **Usar Ollama em servidor remoto ou GPU no RunPod** — consulte os guias de
  [Ollama remoto](ollama-remote-notebook.md) e
  [RunPod por SSH](runpod-ssh.md).
- **Registrar uma rodada reproduzível** — use o
  [registro de experimentos](experimentos/README.md) antes de comparar
  resultados.
- **Acompanhar o piloto ampliado de 80 casos** — consulte o registro
  [`pilot_080`](experimentos/2026-11-04-pilot-080.md), que preserva a decisão
  de amostragem, os artefatos esperados e os gates da rodada.
- **Criar ou atualizar um procedimento** — use o
  [guia de autoria de runbooks](guias/README.md).

```text
Notebook 1: auditoria + split diagnóstico em memória
          ↓
Notebook 2: GPT A + GPT B + Qwen inicial independentes
          ↓
Notebook 3: conformidade + acordo GPT + candidatos anônimos
          ↓
XLSX: aprovação, correção ou rejeição humana do piloto
          ↓
Notebook 4: validação do XLSX + gold estruturado + split agrupado
          ↓
Notebook 5: runner externo + análise de baselines/SFT/ablação DPO
          ↓
Notebook 6: avaliação final + análise de erros + release
```

Para a HateBR, a tarefa principal adotada é `offensive/non_offensive`.
`label_final` permanece o gold binário; dois GPTs e o Qwen inicial propõem a
estrutura no Notebook 2. O Notebook 3 mede conformidade, compara os GPTs e
apresenta os candidatos de forma anônima. Humanos decidem o gold estruturado no
XLSX, sem uma segunda revisão do Qwen, e o Notebook 4 valida esse retorno antes
de congelar o split agrupado. Os Notebooks 5 e 6 usam somente modelos abertos.

## Organização e fontes de verdade

| Local | Responsabilidade |
|---|---|
| `PLANO_TECNICO_NOTEBOOKS.md` | fonte de verdade para o plano técnico, a sequência, os contratos e os gates dos notebooks |
| `README.md` | instalação, execução mínima e visão do software existente |
| `docs/estudo-orientado/` | objetivo acadêmico, conceitos, dados, avaliação e roadmap |
| `docs/guia-guard-post-treinamento/` | guia pedagógico das decisões entre anotação, SFT e pós-treinamento |
| `docs/guias/` | procedimentos operacionais reproduzíveis |
| `docs/experimentos/` | metadados e conclusões de rodadas executadas |
| `docs/decisoes/` | decisões metodológicas já adotadas |
| `docs/archive/` | documentação substituída, preservada apenas como histórico |

Resultados brutos, respostas de modelos e outros artefatos potencialmente
sensíveis permanecem em `outputs/`, fora do Git. A conclusão e os metadados
necessários para reproduzir uma rodada devem ser registrados separadamente, sem
copiar textos sensíveis.
