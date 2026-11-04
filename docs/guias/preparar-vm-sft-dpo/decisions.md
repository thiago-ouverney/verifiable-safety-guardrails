# Decisões operacionais

## D-001 — Snapshot mínimo em VM compartilhada

- **Status:** aceita.
- **Contexto:** a VM da UFF é compartilhada e não possui o alias SSH pessoal
  usado no computador local.
- **Decisão:** não configurar GitHub autenticado na VM. Enviar somente os
  arquivos necessários via `rsync`, excluindo repositório Git, segredos, dados,
  outputs, ambientes e caches.
- **Consequência:** a VM recebe um snapshot descartável; mudanças relevantes e
  artefatos sanitizados precisam ser copiados de volta explicitamente.
- **Transporte:** alias SSH `uff-delta`; destino privado `~/vsg-smoke`.

## D-002 — Checkpoint reduzido para smoke

- **Status:** aceita para validação técnica.
- **Contexto:** a RTX 3050 oferece 8 GB de VRAM, insuficientes para assumir DPO
  confortável com Qwen 3B/4B.
- **Decisão:** usar `Qwen/Qwen2.5-0.5B-Instruct` com QLoRA 4-bit e sequência
  curta nos smokes de SFT e DPO.
- **Consequência:** sucesso demonstra integração, não qualidade nem
  viabilidade da configuração experimental final.

## D-003 — Stack de treinamento fixada

- **Status:** aceita para o smoke.
- **Decisão:** declarar `datasets==5.0.1`, `peft==0.21.2` e `trl==1.17.1` em
  um extra `training` condicionado a Python 3.11+, mantendo Torch,
  Transformers, Accelerate e bitsandbytes no extra `gpu` existente.
- **Racional:** as versões suportam Python 3.12 e os requisitos publicados do
  TRL são compatíveis com Torch 2.8.0 e Transformers 4.57.6 do lock atual.
- **Referências:** `https://pypi.org/project/trl/1.17.1/`,
  `https://pypi.org/project/peft/0.21.2/` e
  `https://pypi.org/project/datasets/5.0.1/`.
- **Correção:** `datasets==5.1.0` foi rejeitado pelo resolvedor por conflito
  de `huggingface-hub` com Transformers 4.x; não deve ser forçado com
  `--frozen`.
