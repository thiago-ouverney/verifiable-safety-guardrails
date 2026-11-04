# Preparar a VM para smokes de SFT e DPO

## Objetivo

Preparar uma VM Linux com GPU NVIDIA para executar smokes reproduzíveis de um
passo de SFT e DPO com QLoRA, sem usar o split de teste e sem tratar o smoke
como resultado experimental.

## Responsabilidades

- **Usuário:** executa comandos e mudanças na VM da UFF e no GitHub.
- **Codex:** prepara o plano, interpreta evidências sanitizadas e mantém este
  runbook.
- **Alias SSH da VM:** `uff-delta`.

## Escopo

Inclui diagnóstico da VM, acesso ao repositório, ambiente Python isolado,
dependências de treino, carregamento quantizado e smokes de SFT e DPO.

Não inclui treinamento completo, uso de `test`, publicação de checkpoints,
alteração global de CUDA/driver ou exposição de serviços na rede.

## Estado e estimativa

| Fase | Responsável | Estado | Estimativa | Evidência ou bloqueio |
|---|---|---|---:|---|
| Preflight de hardware e sistema | Usuário | aceito com limitação | 10–15 min | RTX 3050 8 GB; RAM e disco suficientes |
| Transferência do projeto | Usuário | aceita | 10–25 min | snapshot sanitizado em `~/vsg-smoke` |
| Configuração de modelo e QLoRA | Misto | aceita para smoke | 10–20 min | Qwen2.5 0.5B, QLoRA 4-bit |
| Bootstrap do `uv` | Usuário | aceito | 1–3 min | `uv 0.9.5` em `~/.local/bin` |
| Dependências de treinamento | Misto | aceita | 15–35 min | lock válido com `datasets`, `peft` e `trl` |
| Sincronização do lock | Usuário | aceita | 3–10 min | hashes idênticos; 139 pacotes resolvidos |
| Instalação remota | Usuário | aceita | 25–60 min | stack importada; CUDA e BF16 disponíveis |
| Carregamento QLoRA | Usuário | aceito | 15–45 min | geração `OK`; pico de 472 MiB |
| Smoke SFT | Usuário | aceito | 15–40 min | loss 5,5791; adapter recarregado; pico 838 MiB |
| Smoke DPO | Usuário | aceito | 20–45 min | loss 0,693147; adapter recarregado; pico 860 MiB |

Estimativa total inicial: 2–4 horas decorridas. Confiança média; downloads,
permissões SSH e o limite de 8 GB de VRAM dominam a variação.

Estado final do preflight: concluído. A VM executou smokes completos de SFT e
DPO com QLoRA, incluindo persistência e recarga dos adapters.

## Critérios de aceite

- CUDA fica acessível dentro da `.venv` sem alterar o driver do host.
- Dependências de treino ficam declaradas e fixadas no projeto.
- Um modelo compatível carrega em 4 bits sem erro de memória.
- Um passo de SFT produz loss finita e adapter recarregável.
- Um passo de DPO produz loss finita usando pares `chosen/rejected` de smoke.
- Configuração, logs e artefatos ficam rastreáveis; segredos não são
  registrados.

## Limitações atuais

A GPU possui 8 GB de VRAM. O ambiente pode validar o pipeline com QLoRA e um
checkpoint menor, mas não deve ser considerado suficiente para DPO confiável
com Qwen 3B/4B. O smoke valida integração, não qualidade científica.

Por ser uma máquina compartilhada, o projeto será enviado como snapshot mínimo
via `rsync`, sem `.git`, `.env`, dados, outputs ou caches. O checkpoint público
será baixado anonimamente do Hugging Face para um cache pertencente ao usuário.
