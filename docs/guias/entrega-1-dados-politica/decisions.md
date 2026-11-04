# Registro de decisões — Entrega 1

Este arquivo acompanha as decisões operacionais em ordem cronológica. Quando
uma decisão é revista, o registro anterior é preservado e a decisão mais
recente explicita o que foi substituído.

## Decisões adotadas

### GI-001 — Propriedade da execução

- **Estado:** adotada em 2026-11-01.
- **Decisão:** o usuário executa comandos e escreve/roda o notebook; o Codex
  mantém o plano e a documentação, faz checagens somente leitura e valida as
  evidências devolvidas.
- **Motivo:** preservar a fronteira explicitamente solicitada e permitir
  aprendizado conjunto.
- **Consequência:** nenhuma célula ou comando proposto será tratado como
  executado antes da evidência do usuário.
- **Revisão posterior:** a autorização explícita para implementar o plano
  substituiu essa divisão de responsabilidades somente para a construção do
  Notebook 1; o registro original é mantido como histórico.

### GI-002 — Local da documentação operacional

- **Estado:** adotada em 2026-11-01.
- **Decisão:** manter o acompanhamento em
  `docs/guias/entrega-1-dados-politica/`.
- **Motivo:** runbooks reproduzíveis pertencem a `docs/guias/` neste projeto.
- **Consequência:** `README.md`, `runbook.md`, `session-log.md`, `decisions.md`
  e `relatorio-final.md` formam a trilha operacional.

### GI-003 — Segurança dos outputs

- **Estado:** adotada em 2026-11-01.
- **Decisão:** outputs persistidos e documentação não exibirão comentários,
  URLs, contas ou linhas brutas; somente agregados e identificadores técnicos
  não pessoais serão copiados para a trilha auditável.
- **Motivo:** a base contém conteúdo ofensivo e potencialmente identificável.
- **Consequência:** inspeções manuais permanecem locais no notebook ou em
  `outputs/`, e o usuário retorna apenas evidência sanitizada.
- **Revisão posterior:** para o Notebook 1 simplificado, os resultados seguros
  permanecem somente nas células e nenhum arquivo é criado em `outputs/`.

### GI-004 — Notebook isolado

- **Estado:** adotada em 2026-11-01.
- **Decisão:** construir `notebooks/entrega_1_auditoria_hatebr.ipynb` sem
  modificar os notebooks exploratórios existentes.
- **Motivo:** preservar histórico e evitar misturar auditoria metodológica com
  smoke tests de inferência.
- **Consequência:** o notebook novo será o artefato reexecutável da Entrega 1.

### GI-005 — Fonte completa e armazenamento local da auditoria

- **Estado:** adotada em 2026-11-01 por confirmação explícita do usuário;
  promoção para `docs/decisoes/` condicionada à identificação da revisão
  upstream no Gate 2.
- **Decisão:** usar a `HateBR.csv` completa como fonte autoritativa da auditoria
  e mantê-la em `notebooks/data/HateBR.csv`, ignorada explicitamente pelo Git.
  Manter `hatebr_compat.csv` somente como artefato derivado histórico do
  pipeline.
- **Alternativa rejeitada:** auditar somente `hatebr_compat.csv`, que descarta
  votos dos anotadores, URL do post e conta de origem e renomeia incorretamente
  a tarefa como `hate/non_hate`.
- **Motivo:** origem, desacordo entre anotadores, agrupamento por fonte e
  semântica original são critérios da Entrega 1; ignorar o arquivo preserva o
  caminho de trabalho sem incorporá-lo ao histórico do repositório.
- **Consequência:** os oito campos originais serão auditados; a tabela canônica
  derivada usará `offensive/non_offensive`; a origem e o hash serão registrados
  no Git, enquanto o arquivo bruto continuará local e ignorado.
- **Revisão posterior:** GI-006 substitui o caminho da fonte por
  `data/HateBR.csv` e retira fixação upstream, hash e licença do escopo atual.
  Esta decisão permanece apenas para registrar a evolução do trabalho.

### GI-006 — Escopo pontual e split simples por ID

- **Estado:** adotada em 2026-11-01 por solicitação explícita do usuário.
- **Decisão:** usar diretamente `data/HateBR.csv`, mapear `label_final` para
  `offensive/non_offensive` e criar `train`, `calibration` e `test` somente em
  memória. O split 80/10/10 será feito após ordenação por ID, com duas chamadas
  estratificadas de `train_test_split` e seed 42.
- **Simplificações:** não fixar commit, hash ou licença; não criar dataclasses,
  módulo auxiliar, política v1 ou revisão manual; não persistir perfil,
  manifesto ou datasets derivados; não chamar LLMs.
- **Limitação aceita:** não agrupar por `links_post`, conta ou texto duplicado.
  Assim, exemplos ligados ao mesmo post podem atravessar partições e causar
  leakage. O risco é aceito nesta primeira versão e deve permanecer explícito
  no notebook e na documentação.
- **Motivo:** a entrega atual é uma exploração pontual; contratos e mecanismos
  adicionais aumentariam a complexidade sem contribuir para o objetivo
  imediato.
- **Consequência:** os resultados do run ficam apenas nas células do notebook;
  uma estratégia anti-leakage e a materialização dos datasets ficam para uma
  decisão futura, caso se tornem necessárias.

## Itens do desenho anterior não incorporados

As propostas de identificar revisão upstream, normalizar duplicatas, criar uma
política v1, revisar uma amostra manual e envolver um segundo revisor não são
pendências do Notebook 1 simplificado. Elas só devem voltar ao planejamento por
uma nova decisão explícita.
