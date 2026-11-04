---
name: planejamento-exploratorio-enxuto
description: >-
  Elabora planos simples e proporcionais para notebooks, análises de dados
  pontuais, protótipos e primeiras versões. Use automaticamente quando o
  usuário pedir um plano de etapas para trabalho exploratório ou mencionar
  simplicidade, fluxo sequencial, escopo pontual, evitar persistência,
  contratos desnecessários ou overengineering.
---

# Planejamento exploratório enxuto

## Objetivo

Produzir o menor plano capaz de entregar um resultado útil e verificável,
separando necessidades atuais de endurecimentos que podem ser feitos depois.

## Quando aplicar

Aplique quando o trabalho for:

- exploratório, pontual, inicial ou baseado em notebook;
- uma primeira versão para conhecer dados ou validar uma hipótese;
- solicitado com ênfase em simplicidade ou execução sequencial.

Não aplique estas simplificações automaticamente quando o usuário pedir:

- código de produção ou biblioteca reutilizável;
- protocolo científico definitivo;
- pipeline recorrente ou compartilhado;
- requisitos formais de auditoria, segurança ou compliance.

Nesses casos, dimensione o rigor ao objetivo declarado.

## Processo

1. Inspecione o que já existe no repositório.
2. Defina o menor resultado necessário para concluir a etapa atual.
3. Reutilize dados, convenções e dependências disponíveis.
4. Remova componentes que não tenham um consumidor imediato.
5. Identifique riscos metodológicos relevantes.
6. Documente riscos aceitos sem ampliar silenciosamente o escopo.
7. Proponha validações proporcionais ao risco da entrega.

## Padrões de simplicidade

Para trabalhos exploratórios, prefira:

- notebook linear, executado de cima para baixo;
- lógica local no notebook enquanto permanecer pequena;
- operações consolidadas de pandas e scikit-learn;
- poucas constantes explícitas, próximas de onde são usadas;
- somente dependências diretamente necessárias;
- resultados agregados apresentados no próprio notebook.

Evite por padrão:

- dataclasses e classes de configuração;
- contratos tipados usados uma única vez;
- módulos auxiliares criados apenas para organização;
- parâmetros de liga/desliga;
- factories, registries ou sistemas de plugins;
- abstrações para possibilidades futuras;
- infraestrutura de persistência sem consumidor definido.

## Dados e proveniência

Use os dados e metadados já disponíveis.

Não transforme commit Git, SHA-256, licença ou proveniência em novos gates,
contratos ou automações, salvo quando isso fizer parte explícita do objetivo.

Não omita uma restrição legal ou de segurança conhecida. Se ela for relevante,
registre-a e peça decisão somente quando impedir o trabalho atual.

## Splits exploratórios

Quando um split for necessário e não houver protocolo mais rigoroso definido:

- use `train_test_split`;
- estratifique pela classe quando aplicável;
- use seed explícita;
- ordene a entrada por ID para reprodutibilidade;
- mantenha as atribuições em memória;
- valide tamanhos, classes, exclusividade e determinismo.

Não introduza automaticamente:

- `GroupKFold` ou `StratifiedGroupKFold`;
- componentes anti-leakage;
- hashes de grupos;
- normalização avançada;
- manifests ou datasets físicos.

Se houver risco conhecido de leakage, documente-o como limitação aceita da
versão exploratória. Não descreva o split como adequado para avaliação
científica definitiva.

## Persistência

Mantenha em memória, por padrão:

- splits;
- perfis de dataset;
- tabelas intermediárias;
- manifests exploratórios.

Não crie JSONs, CSVs derivados ou cópias do dataset sem necessidade explícita.

Preserve somente os resultados necessários para interpretar o run, como:

- verificações agregadas;
- tabelas resumidas;
- métricas;
- gráficos.

Não exponha textos, URLs, contas ou identificadores sensíveis quando agregados
forem suficientes.

## Quando adicionar complexidade

Adicione um componente somente se pelo menos uma condição for verdadeira:

- o usuário o solicitou;
- existe um consumidor atual identificado;
- ele é necessário para a validação pedida;
- sua ausência cria um risco incompatível com o objetivo atual;
- uma convenção obrigatória do repositório o exige.

Caso contrário, coloque-o em “Etapas posteriores” ou simplesmente omita-o.

## Formato do plano

Use esta estrutura:

### Resultado esperado

Uma descrição curta do artefato final e do que ficará comprovado.

### Etapas

Passos sequenciais, cada um com uma entrega observável.

### Decisões de simplicidade

Somente decisões materiais que expliquem o que deliberadamente não será
implementado.

### Validação

Checagens experimentais e estáticas proporcionais ao risco.

### Etapas posteriores

Inclua apenas endurecimentos realmente relevantes. Não os apresente como
requisitos da entrega atual.

## Checklist final

Antes de apresentar o plano, confirme:

- [ ] Cada componente resolve uma necessidade atual.
- [ ] O notebook pode ser seguido sequencialmente.
- [ ] Não há contratos ou persistência sem consumidor.
- [ ] Riscos conhecidos estão documentados.
- [ ] Propostas futuras não foram transformadas em requisitos.
- [ ] A validação comprova o resultado solicitado.
