# Registro de experimentos

O diretório guarda o contexto mínimo de cada rodada que possa informar uma
decisão. Outputs brutos continuam em `outputs/` e são ignorados pelo Git porque
podem conter textos sensíveis e respostas de modelos.

## Quando criar um registro

Crie `docs/experimentos/YYYY-MM-DD-<run-id>.md` para uma execução que será
comparada, discutida ou reutilizada. Não é necessário registrar tentativas
descartáveis de ambiente.

## Template

```md
# <run-id>

**Data:** YYYY-MM-DD<br>
**Tipo:** fixture | baseline | anotação | avaliação | treinamento<br>
**Status:** em andamento | concluído | invalidado

## Pergunta

Que decisão ou hipótese esta rodada informa?

## Configuração

- código/commit:
- dados e split (origem, versão, hash quando aplicável):
- política e versão do schema:
- modelo, revisão e provedor:
- prompt e parâmetros de geração:
- seed, hardware e ambiente:

## Artefatos locais

- paths em `outputs/` ou armazenamento externo, sem copiar conteúdo sensível:

## Resultado

Relate métricas semânticas e verificadores determinísticos em blocos separados.

## Conclusão e limites

O que esta rodada permite concluir, o que não permite e qual é o próximo passo?
```

## Regras

- Não use fixture sintético como resultado científico.
- Não use dados de teste para escolher prompt, pesos de reward ou checkpoint.
- Uma mudança de política, schema, dados, modelo ou decodificação cria nova
  configuração; não a compare como se fosse a mesma condição.
- Atualize o [estado do estudo](../estudo-orientado/00-estado-atual.md) e o
  roadmap quando a rodada fechar um gate, não apenas quando gerar números.
