# Log de sessão — Entrega 1: dados e política

## 2026-11-01 19:31 -03 — Início da implementação guiada

- **Solicitação do usuário:** construir em conjunto um notebook que resolva os
  critérios da Entrega 1; o usuário executará comandos e código, e o Codex
  apoiará desenvolvimento, decisões e relatório final Markdown.
- **Orientação fornecida:** estabelecido modelo `guided-implementation`, com
  execução pertencente ao usuário e documentação/validação pertencentes ao
  Codex.
- **Resultado real sanitizado:** branch `main`; Python 3.13.9; pandas 3.0.6;
  scikit-learn 1.9.1; Pydantic 2.13.5; Jupyter e ipykernel disponíveis; notebook
  alvo ainda inexistente. O worktree possui alterações preexistentes.
- **Decisão e justificativa:** usar
  `docs/guias/entrega-1-dados-politica/` como fonte operacional de verdade,
  compatibilizando o skill com a convenção do projeto para runbooks.
- **Estimativa:** 5h40–8h50 de trabalho ativo; 3–6 dias decorridos com revisão;
  confiança média até concluir proveniência e confirmar revisores.
- **Documentos alterados:** `docs/README.md`, `docs/guias/README.md` e os arquivos
  deste diretório.
- **Próxima ação e proprietário:** usuário cria o notebook e retorna o
  `preflight_evidence` do Gate 1.
- **Status:** aguardando usuário.

## 2026-11-01 19:35 -03 — Evidência recebida, persistência pendente

- **Evidência retornada pelo usuário:** versões, caminho, SHA-256, shape,
  colunas, distribuição de classes e contagens de vazios coincidiram com a
  expectativa do Gate 1.
- **Checagem somente leitura do Codex:** o caminho do notebook existe, mas o
  arquivo tem 0 bytes e ainda não contém JSON ou as células executadas.
- **Decisão e justificativa:** não aceitar o gate nem avançar para proveniência
  até o notebook estar salvo e sintaticamente válido.
- **Estimativa:** sem revisão do total; correção esperada em 2–5 minutos.
- **Documentos alterados:** `README.md`, `runbook.md` e `session-log.md` desta
  iniciativa.
- **Próxima ação e proprietário:** usuário salva o notebook e retorna a
  confirmação de validade; Codex faz a checagem somente leitura.
- **Status:** aguardando usuário.

## 2026-11-01 19:36 -03 — Gate 1 aceito e fonte completa selecionada

- **Evidência recebida:** o usuário informou que salvou o notebook e questionou
  o uso da base derivada em vez da `HateBR.csv` completa.
- **Checagens somente leitura do Codex:** notebook com 2.999 bytes, JSON válido
  e evidência do preflight persistida; `HateBR.csv` local com 1.128.085 bytes,
  SHA-256 `0586a15eea2d9e7743b19ccd5385eedf4074ccf4cfc530cc161bbd3fe5b1ec15`,
  7.000 linhas, oito colunas, classes 3.500/3.500 e nenhum campo vazio.
- **Decisão e justificativa:** aceitar o Gate 1; usar a tabela completa como
  fonte autoritativa da auditoria e a tabela `compat` apenas para rastrear a
  derivação histórica. A fonte completa preserva votos e origem necessários à
  Entrega 1.
- **Estimativa:** Gate 2 permanece em 45–90 minutos; estimativa total inalterada.
- **Documentos alterados:** `README.md`, `runbook.md`, `decisions.md` e
  `session-log.md` desta iniciativa.
- **Próxima ação e proprietário:** usuário executa o Comando 2.1 e as Células
  2.2–2.3, retornando somente os três dicionários sanitizados.
- **Status:** aguardando usuário.

## 2026-11-01 19:39 -03 — Armazenamento local confirmado pelo usuário

- **Solicitação e confirmação do usuário:** manter `HateBR.csv` em
  `notebooks/data/` e excluí-la explicitamente do Git, em vez de movê-la para
  `outputs/`. O usuário também solicitou que decisões materiais sejam
  apresentadas antes de registradas como adotadas.
- **Ação do Codex autorizada pelo usuário:** incluída a entrada exata
  `/notebooks/data/HateBR.csv` no `.gitignore`; nenhum dado foi movido ou
  removido.
- **Decisão e justificativa:** manter o caminho local usado pelo notebook e
  evitar rastreamento acidental, preservando proveniência e hash em documentação.
- **Estimativa:** Gate 2 permanece em 45–90 minutos; a substituição removeu a
  movimentação de arquivo prevista, sem alterar o total de forma material.
- **Documentos alterados:** `.gitignore`, `README.md`, `runbook.md`,
  `decisions.md` e `session-log.md` desta iniciativa.
- **Próxima ação e proprietário:** usuário executa a checagem 2.1 e as Células
  2.2–2.3 com `RAW_DATASET_PATH` em `notebooks/data/HateBR.csv`.
- **Status:** aguardando usuário.

## 2026-11-01 20:48 -03 — Escopo simplificado e implementação autorizada

- **Solicitação do usuário:** implementar o Notebook 1 como uma exploração
  pontual da HateBR, retirando contratos e controles que não contribuem para o
  objetivo imediato.
- **Decisão e justificativa:** usar diretamente `data/HateBR.csv`, adotar a
  tarefa `offensive/non_offensive` e executar um split estratificado 80/10/10
  por ID, com duas chamadas de `train_test_split` e seed 42. A simplicidade é
  intencional para esta primeira versão.
- **Limitação aceita:** não agrupar por `links_post`; exemplos do mesmo post
  podem atravessar partições, criando risco conhecido de leakage.
- **Itens retirados do escopo:** fixação de commit, hash e licença; política
  v1; revisão manual; módulo auxiliar; dataclasses; agrupamento anti-leakage;
  perfil, manifesto e datasets persistidos; chamadas a LLMs.
- **Saída definida:** tabelas, gráficos e validações permanecem somente no
  notebook; nenhum resultado do run é escrito em `outputs/`.
- **Histórico preservado:** as entradas anteriores registram o desenho então
  vigente, mas GI-006 passa a representar a decisão atual.
- **Documentos reconciliados:** `README.md`, `runbook.md`, `decisions.md`,
  `session-log.md`, `relatorio-final.md` e o índice `docs/guias/README.md`.
- **Próxima ação e proprietário:** Codex implementa e executa o notebook; a
  evidência final deve permanecer nas próprias células.
- **Status:** implementação em andamento.

## 2026-11-01 20:52 -03 — Implementação e validação concluídas

- **Resultado real sanitizado:** as 9 células de código executaram sem erro e
  produziram 12 outputs agregados no próprio notebook.
- **Split confirmado:** 5.600 IDs em `train`, 700 em `calibration` e 700 em
  `test`; o treino contém 2.800 itens de cada classe e as demais partições, 350
  de cada classe.
- **Reprodutibilidade:** a repetição das duas chamadas com seed 42 devolveu as
  mesmas atribuições de IDs.
- **Privacidade:** a tabela de extremos foi limitada a ID, label e
  comprimentos; a inspeção anterior ao salvamento não encontrou valores brutos
  de `comentario`, `links_post` ou `account_post` nos outputs. Os nomes dos
  campos aparecem apenas nos resumos de schema e ausências.
- **Persistência:** somente o notebook contém os resultados do run; nenhum
  perfil, manifesto, CSV de split ou dataset derivado foi criado.
- **Limitação mantida:** o split continua sendo feito por ID, sem agrupamento
  por `links_post`, e o risco de leakage permanece aceito e documentado.
- **Status:** Entrega 1 concluída segundo os critérios do desenho simplificado.
