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
