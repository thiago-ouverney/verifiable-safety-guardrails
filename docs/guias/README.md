# Guias operacionais

Runbooks descrevem procedimentos que uma pessoa consegue executar e verificar.
Eles não substituem a política do estudo nem o roadmap.

## Guias disponíveis

| Guia | Quando usar |
|---|---|
| [Notebook 1 — exploração simples da HateBR](entrega-1-dados-politica/README.md) | explorar a fonte local e validar um split 80/10/10 por ID, somente em memória |
| [Executar o baseline observacional](executar-baseline-observacional.md) | validar o fluxo com fixture ou rodar uma inferência controlada |
| [Preparar VM para SFT e DPO](preparar-vm-sft-dpo/README.md) | validar GPU, ambiente e smokes de treinamento em gates |
| [Ollama remoto com notebook](../ollama-remote-notebook.md) | operar um modelo Ollama por túnel SSH |
| [RunPod com GPU via SSH](../runpod-ssh.md) | preparar inferência Hugging Face em GPU remota |
| [Registrar experimento](../experimentos/README.md) | preservar o contexto de uma rodada comparável |

## Contrato de um novo runbook

Todo guia novo deve declarar, nesta ordem:

1. objetivo e resultado esperado;
2. pré-requisitos e limites de segurança/custo;
3. entradas, comandos e saídas produzidas;
4. como validar o resultado e diagnosticar uma falha comum;
5. artefatos e metadados a registrar;
6. links para política, protocolo ou decisão que o procedimento implementa.

Um procedimento ainda incompleto deve declarar seu estado e a limitação, em vez
de aparentar ser reproduzível.
