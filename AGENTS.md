# Diretrizes do projeto

Este repositório segue um fluxo exploratório de ciência de dados, centrado em
notebooks, inspeção de amostras e análise reproduzível de experimentos.

- Não adote TDD neste projeto.
- Não crie nem execute testes unitários, salvo quando o usuário pedir
  explicitamente.
- Prefira operações vetorizadas de pandas e implementações consolidadas de
  bibliotecas científicas, como scikit-learn, em vez de reimplementar métricas.
- Valide mudanças pelo fluxo experimental relevante, com inspeção de dados,
  notebooks e checagens estáticas proporcionais ao risco.
- Preserve separadamente métricas semânticas, verificadores determinísticos e
  artefatos de cada execução.

## Documentação do estudo

- O plano técnico canônico dos notebooks está em
  `PLANO_TECNICO_NOTEBOOKS.md`, na raiz do projeto. Esse arquivo local é a
  **fonte de verdade** para escopo, sequência, contratos, entradas, saídas e
  gates dos notebooks.
- O Google Docs
  `https://docs.google.com/document/d/15p8MpX0OUS5PL66i9hJVzWHBh-n2bfkZOTu6KgJ6dVc/edit?usp=drivesdk`
  é um espelho para leitura e colaboração humana, não a fonte canônica.
- Toda alteração no plano técnico deve ser feita primeiro em
  `PLANO_TECNICO_NOTEBOOKS.md` e, na mesma tarefa, refletida no Google Docs.
  Uma alteração não está concluída enquanto os dois locais não estiverem
  sincronizados e verificados.
- Se houver divergência, preserve o conteúdo local, trate-o como correto e
  atualize o Google Docs para reconciliar o espelho. Não sobrescreva o arquivo
  local com conteúdo do Google Docs sem uma decisão explícita do usuário.
- Se o Google Docs estiver indisponível, não declare a sincronização como
  concluída: registre a pendência e informe o bloqueio ao usuário.
- Use `docs/README.md` como porta de entrada e mantenha os links quando criar
  ou mover documentação.
- Procedimentos reproduzíveis ficam em `docs/guias/`; objetivo, resultado
  esperado, validação e limitações são obrigatórios.
- O estado e os gates metodológicos ficam em `docs/estudo-orientado/`; decisões
  adotadas ficam em `docs/decisoes/` e propostas ainda abertas não devem ser
  descritas como fatos.
- Registre rodadas comparáveis em `docs/experimentos/`, mantendo outputs brutos
  e textos potencialmente sensíveis em `outputs/`, fora do Git.

## Visão compartilhável do experimento

- `docs/estudo-orientado/07-visoes-experimentais.md` é a visão viva das dez
  frentes experimentais. Quando uma tarefa mudar o estado, a pendência ou a
  evidência de uma dessas frentes, atualize esse arquivo na mesma tarefa.
- O Google Doc
  `https://docs.google.com/document/d/1WBRnrxAaCNzpNA-2RgmsJewN9ABSyL-I9FsNxdNBZII/edit?usp=drivesdk`
  é um snapshot congelado de 04/11/2026. Ele não precisa acompanhar o Markdown
  e não bloqueia a conclusão de tarefas posteriores.
- A atualização desse snapshot fica sob responsabilidade do usuário ou ocorre
  somente quando ele pedir explicitamente.
- Nem o Markdown nem o snapshot substituem o plano técnico canônico em
  `PLANO_TECNICO_NOTEBOOKS.md`.

## Planejamento exploratório

Ao elaborar planos para notebooks, protótipos ou análises pontuais, aplique a
skill `planejamento-exploratorio-enxuto`.
