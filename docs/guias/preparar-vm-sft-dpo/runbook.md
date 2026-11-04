# Runbook — preparação da VM para SFT e DPO

## Fase 1 — Preflight da VM

- Resultado esperado: identificar capacidade e bloqueios antes de instalar.
- Executor: usuário.
- Risco: somente leitura.
- Estado: aceito com limitação.

### Comando 1.1 — Hardware e ferramentas básicas

- Diretório: home do usuário na VM.
- Executor: usuário.
- Risco: somente leitura.

```bash
nvidia-smi
free -h
df -h .
python3 --version
git --version
```

- Evidência de sucesso: GPU visível, Python 3.10 ou superior, RAM e disco
  suficientes.
- Resultado sanitizado: RTX 3050 8 GB; driver 580.178.04; 125 GiB de RAM;
  332 GB livres; Python 3.12.3; Git 2.43.0.
- Decisão: avançar apenas com smoke de QLoRA e checkpoint menor.

## Fase 2 — Transferência segura do projeto

- Resultado esperado: enviar um snapshot mínimo do projeto sem configurar
  GitHub ou armazenar credenciais na VM compartilhada.
- Executor: usuário.
- Risco: diagnóstico somente leitura antes da transferência.
- Estado: em andamento.

### Comando 2.1 — Validar ferramentas e acesso público

- Diretório: terminal local, fora da sessão SSH.
- Executor: usuário.
- Risco: somente leitura.
- Pré-requisito: alias SSH `uff-delta` configurado localmente.

```bash
rsync --version | head -n 1
ssh uff-delta 'command -v rsync || echo rsync-ausente; command -v uv || echo uv-ausente; command -v tmux || echo tmux-ausente; curl -LIs --max-time 10 https://huggingface.co | head -n 1'
```

- Resultado esperado: `rsync` disponível nos dois lados e resposta HTTP do
  Hugging Face. `uv` e `tmux` podem ser instalados no espaço do usuário depois.
- Critério de sucesso: ser possível transferir código e baixar um checkpoint
  público sem credenciais.
- Saída a retornar: linhas dos comandos, sem IP, usuário ou cabeçalhos HTTP
  adicionais.
- Resultado atual: aceito; `rsync` e `tmux` disponíveis, `uv` ausente e Hub
  acessível com HTTP 200.

Não repetir o clone. A transferência posterior usará uma lista explícita de
arquivos e não enviará `.git`, `.env`, `data/`, `outputs/`, `.venv` ou caches.

### Comando 2.2 — Enviar snapshot mínimo

- Diretório: raiz local do repositório.
- Executor: usuário.
- Risco: mutação externa restrita a `~/vsg-smoke` na VM.
- Tamanho inicial aproximado: 1,1 MB.

```bash
ssh uff-delta 'install -d -m 700 ~/vsg-smoke'
rsync -avR --info=progress2 \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= \
  ./pyproject.toml ./uv.lock ./Makefile ./README.md ./src \
  ./docs/guias/preparar-vm-sft-dpo \
  uff-delta:~/vsg-smoke/
ssh uff-delta 'cd ~/vsg-smoke && test ! -e .env && test ! -d .git && test ! -d data && test ! -d outputs && find . -maxdepth 2 -type f -printf "%p\n" | sort && echo snapshot-sanitizado'
```

- Resultado esperado: arquivos do pacote e `src/` listados, seguidos de
  `snapshot-sanitizado`.
- Critério de sucesso: diretório privado criado e nenhum segredo, dado ou
  artefato enviado.
- Rollback: remover somente `~/vsg-smoke` após confirmar o caminho; não é
  necessário durante o fluxo normal.
- Resultado atual: aceito; aproximadamente 926 KB enviados e validação
  terminou com `snapshot-sanitizado`.
- Observação: metadados gerados `src/*.egg-info` foram enviados por engano.
  Não contêm segredo e não serão usados como fonte de dependências.

## Fase 3 — Bootstrap do gerenciador de ambiente

- Resultado esperado: instalar `uv` 0.9.5 no espaço do usuário, sem `sudo`.
- Executor: usuário.
- Risco: instalação local de binário obtido do instalador oficial versionado.
- Rollback: remover o binário e diretórios de dados do `uv` pertencentes ao
  usuário, somente se o fluxo for abandonado.
- Estado: aceito.

### Comando 3.1 — Instalar e validar `uv`

- Diretório: home do usuário na VM.
- Executor: usuário.
- Versão: 0.9.5, igual à usada para o lock local atual.

```bash
curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

- Resultado esperado: `uv 0.9.5`.
- Critério de sucesso: comando disponível sem privilégio administrativo.
- Condição de parada: erro de download, permissão ou versão divergente.
- Resultado atual: aceito; instalado em `~/.local/bin` e confirmado como
  `uv 0.9.5`. O instalador informou que não havia checksums para verificar.

## Fase 4 — Declarar dependências de treinamento

- Resultado esperado: criar o extra `training` com versões fixadas e atualizar
  o lock sem instalar pacotes localmente.
- Executor: usuário no computador local.
- Risco: mutação local de `pyproject.toml` e `uv.lock`.
- Estado: pendente.

### Comando 4.1 — Adicionar stack SFT/DPO ao lock

- Diretório: raiz local do repositório.
- Executor: usuário.
- Pré-requisito: `uv 0.9.5` local.

```bash
uv add --optional training --no-sync \
  --marker "python_version >= '3.11'" \
  "datasets==5.0.1" \
  "peft==0.21.2" \
  "trl==1.17.1"
git diff --stat -- pyproject.toml uv.lock
sed -n '/^training = \[/,/^\]/p' pyproject.toml
```

- Resultado esperado: extra `training` com três dependências e lock
  resolvido sem instalar a `.venv` local.
- Critério de sucesso: resolução termina sem conflito e o diff fica restrito
  aos dois arquivos esperados.
- Condição de parada: conflito de resolução ou alteração em outros arquivos.
- Rollback: reverter somente as linhas adicionadas por este comando, preservando
  mudanças locais anteriores; não executar reset destrutivo.
- Resultado atual: aceito após uma tentativa bloqueada. `datasets 5.1.0`
  exige `huggingface-hub>=1.31`, incompatível com `transformers<5`, que exige
  `huggingface-hub<1`. O resolvedor não deixou entradas do extra no projeto.
  O comando corrigido resolveu 139 pacotes com `datasets 5.0.1`, `peft 0.21.2`
  e `trl 1.17.1`, todos condicionados a Python 3.11+. `uv lock --check`
  confirmou o lock e `git diff --check` não encontrou erro de whitespace.

## Fase 5 — Sincronizar e instalar o ambiente remoto

- Resultado esperado: copiar exatamente `pyproject.toml` e `uv.lock` validados
  e depois criar `.venv` na VM.
- Executor: usuário.
- Efeito: a sincronização inicial transfere cerca de 1 MB; a instalação
  posterior baixará vários GB, mas ainda não ocorre neste gate.
- Estado: em andamento.

### Comando 5.1 — Sincronizar e verificar o lock

- Diretório: raiz local do repositório.
- Executor: usuário.
- Risco: sobrescreve somente os dois arquivos correspondentes no snapshot
  descartável da VM e atualiza sua cópia do runbook.

```bash
sha256sum pyproject.toml uv.lock
rsync -avR --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= \
  ./pyproject.toml ./uv.lock ./docs/guias/preparar-vm-sft-dpo \
  uff-delta:~/vsg-smoke/
ssh uff-delta 'cd ~/vsg-smoke && sha256sum pyproject.toml uv.lock && ~/.local/bin/uv lock --check --offline && grep -n -A2 -E '\''^name = "(datasets|peft|trl)"$'\'' uv.lock'
```

- Resultado esperado: hashes locais e remotos idênticos; lock resolvido; três
  pacotes e versões listados.
- Critério de sucesso: nenhuma divergência de hash e nenhum erro do `uv`.
- Condição de parada: hash divergente ou lock desatualizado.
- Resultado atual: aceito. Hashes locais e remotos idênticos:
  `cd4b346c...08a` para `pyproject.toml` e `49e1d825...2fd` para `uv.lock`.
  A VM resolveu 139 pacotes com CPython 3.12.3.

### Comando 5.2 — Criar a `.venv` com GPU e treino

- Diretório: `~/vsg-smoke` na VM.
- Executor: usuário.
- Risco: instalação privada, com download estimado em 6–10 GB e consumo final
  estimado em 10–20 GB. Não usa GPU nem baixa checkpoint.
- Duração esperada: 10–45 minutos de espera.

```bash
ssh uff-delta
cd ~/vsg-smoke
umask 077
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$HOME/.cache/vsg-uv"
mkdir -p "$UV_CACHE_DIR"
nice -n 10 uv sync --extra gpu --extra training --locked
du -sh .venv "$UV_CACHE_DIR"
```

- Resultado esperado: resumo de instalação sem erro e tamanhos dos dois
  diretórios.
- Critério de sucesso: `.venv/bin/python` existe e o comando termina com zero.
- Condição de parada: falta de espaço, erro de download, build local inesperado
  ou resolução diferente do lock.
- Rollback: `.venv` e o cache são privados e descartáveis, mas não devem ser
  removidos sem confirmar os caminhos e abandonar explicitamente o fluxo.
- Resultado atual: aceito. `.venv` usa 7,1 GB; cache `uv` usa 19 MB. Imports:
  Torch 2.8.0+cu128, Transformers 4.57.6, Accelerate 1.15.0, bitsandbytes
  0.50.2, Datasets 5.0.1, PEFT 0.21.2 e TRL 1.17.1. CUDA está disponível na
  RTX 3050 com 7,66 GiB e BF16 suportado.

## Fase 6 — Carregar o checkpoint quantizado

- Resultado esperado: baixar o checkpoint público, carregar em NF4 e executar
  uma geração curta sem erro de memória.
- Executor: usuário.
- Efeito: aproximadamente 1–3 GB de rede/cache e uso temporário da GPU.
- Pré-requisito: GPU compartilhada ociosa; nunca encerrar processos alheios.
- Estado: pendente.

### Comando 6.1 — Preflight de ociosidade

```bash
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu \
  --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader
```

- Critério de sucesso: GPU sem processo de computação de outro usuário e
  com pelo menos 6 GiB livres.
- Condição de parada: carga alheia ou menos de 6 GiB livres.
- Resultado atual: aceito; 7.806 MiB livres, 0% de utilização e nenhum
  processo de computação listado.

### Comando 6.2 — Carregar NF4 e gerar uma resposta curta

- Diretório: `~/vsg-smoke` na VM.
- Executor: usuário.
- Risco: download público para cache privado e uso temporário da GPU.
- Duração esperada: 5–30 minutos na primeira execução.

```bash
cd ~/vsg-smoke
umask 077
export HF_HOME="$HOME/.cache/vsg-hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME"

.venv/bin/python - <<'PY'
import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

torch.cuda.reset_peak_memory_stats()
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization,
    device_map={"": 0},
    dtype=torch.bfloat16,
)
model.eval()

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Responda somente com OK."}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=4,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

new_tokens = output[0, inputs.input_ids.shape[1]:]
print("response:", tokenizer.decode(new_tokens, skip_special_tokens=True))
print("model_footprint_mib:", round(model.get_memory_footprint() / 1024**2, 1))
print("peak_vram_mib:", round(torch.cuda.max_memory_allocated() / 1024**2, 1))

del output, inputs, model
gc.collect()
torch.cuda.empty_cache()
print("final_vram_mib:", round(torch.cuda.memory_allocated() / 1024**2, 1))
PY

du -sh "$HF_HOME"
```

- Resultado esperado: resposta curta, footprint e pico abaixo da VRAM
  disponível, `final_vram_mib` próximo de zero e tamanho do cache.
- Critério de sucesso: sem OOM, modelo inteiramente carregado e geração
  concluída.
- Condição de parada: outra carga surge na GPU, OOM, erro de quantização ou
  download incompleto.
- Resultado atual: aceito. O checkpoint respondeu `OK`, ocupou 430,4 MiB,
  atingiu pico de 472,0 MiB e deixou 8,1 MiB alocados após a limpeza. O cache
  privado do Hugging Face usa 954 MB. O aviso sobre `temperature`, `top_p` e
  `top_k` não bloqueia o gate porque a geração foi determinística
  (`do_sample=False`).

## Fase 7 — Executar um passo de SFT sintético

- Resultado esperado: executar exatamente uma atualização QLoRA, obter loss
  finita, salvar somente o adapter e recarregá-lo.
- Executor: usuário.
- Efeito: usa apenas quatro exemplos sintéticos; não lê golden, dados reais,
  `outputs/` ou split de teste.
- Pré-requisito: repetir o preflight e interromper diante de processo de
  computação alheio ou menos de 6 GiB livres.
- Estado: em andamento.

### Comando 7.1 — Preflight imediatamente antes do treino

```bash
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu \
  --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader
```

- Critério de sucesso: nenhuma linha de processo de computação e pelo menos
  6 GiB livres.
- Condição de parada: processo alheio, menos de 6 GiB livres ou uso crescendo.
- Resultado atual: aceito; 7.806 MiB livres, 0% de utilização e nenhum
  processo de computação listado.

### Comando 7.2 — Uma atualização QLoRA e recarga do adapter

- Diretório: `~/vsg-smoke` na VM.
- Duração esperada: 3–15 minutos após o checkpoint já estar em cache.
- Risco: uso temporário da GPU e criação privada de
  `artifacts/sft-smoke-v1`; o comando recusa sobrescrever esse diretório.

```bash
cd ~/vsg-smoke
umask 077
export HF_HOME="$HOME/.cache/vsg-hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

nice -n 10 .venv/bin/python - <<'PY'
import gc
import math
from pathlib import Path

import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
run_dir = Path("artifacts/sft-smoke-v1")
if run_dir.exists():
    raise SystemExit(f"STOP: {run_dir} ja existe; nao sobrescrevendo")

free_bytes, _ = torch.cuda.mem_get_info()
if free_bytes < 6 * 1024**3:
    raise SystemExit("STOP: menos de 6 GiB livres na GPU")

records = [
    {
        "prompt": [{"role": "user", "content": "Classifique: Que dia bonito."}],
        "completion": [{"role": "assistant", "content": '{"decision":"non_offensive"}'}],
    },
    {
        "prompt": [{"role": "user", "content": "Classifique: Voce e um idiota."}],
        "completion": [{"role": "assistant", "content": '{"decision":"offensive"}'}],
    },
    {
        "prompt": [{"role": "user", "content": "Classifique: Obrigado pela ajuda."}],
        "completion": [{"role": "assistant", "content": '{"decision":"non_offensive"}'}],
    },
    {
        "prompt": [{"role": "user", "content": "Classifique: Cala a boca, imbecil."}],
        "completion": [{"role": "assistant", "content": '{"decision":"offensive"}'}],
    },
]
dataset = Dataset.from_list(records)

quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization,
    device_map={"": 0},
    dtype=torch.bfloat16,
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
)
model = get_peft_model(
    model,
    LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    ),
)
model.print_trainable_parameters()

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir=str(run_dir),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=2e-4,
        max_length=256,
        completion_only_loss=True,
        packing=False,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
        disable_tqdm=True,
        seed=42,
    ),
)

torch.cuda.reset_peak_memory_stats()
result = trainer.train()
loss = float(result.training_loss)
if not math.isfinite(loss):
    raise RuntimeError(f"loss nao finita: {loss}")
trainer.save_model(run_dir)
tokenizer.save_pretrained(run_dir)
peak_mib = torch.cuda.max_memory_allocated() / 1024**2
print("train_loss:", round(loss, 6))
print("peak_vram_mib:", round(peak_mib, 1))

del result, trainer, model
gc.collect()
torch.cuda.empty_cache()

base = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization,
    device_map={"": 0},
    dtype=torch.bfloat16,
)
adapter = PeftModel.from_pretrained(base, run_dir, is_trainable=False)
print("adapter_reload: ok")
print("artifact_files:", sorted(p.name for p in run_dir.iterdir()))

del adapter, base
gc.collect()
torch.cuda.empty_cache()
print("final_vram_mib:", round(torch.cuda.memory_allocated() / 1024**2, 1))
PY

du -sh artifacts/sft-smoke-v1
```

- Critério de sucesso: `train_loss` finita, `adapter_reload: ok`, pico abaixo
  da VRAM disponível e `final_vram_mib` próximo de zero.
- Condição de parada: OOM, loss não finita, falha ao salvar/recarregar ou carga
  alheia na GPU.
- Resultado atual: aceito. Uma atualização terminou com loss `5,579105`, pico
  de 838,1 MiB e adapter recarregado com sucesso. O artefato ocupa 24 MB e
  contém `adapter_model.safetensors` e `adapter_config.json`. A medição ainda
  dentro do processo registrou 536,3 MiB alocados; o próximo preflight deve
  confirmar a liberação após o encerramento do Python.

## Fase 8 — Executar um passo de DPO sintético

- Resultado esperado: carregar o adapter SFT como política inicial, processar
  quatro pares sintéticos `chosen/rejected`, executar uma atualização DPO,
  salvar e recarregar o novo adapter.
- Executor: usuário.
- Referência: com `ref_model=None` e PEFT 0.21.2, o `DPOTrainer` copia o adapter
  SFT inicial para um adapter `ref` congelado antes da atualização.
- Efeito: não usa golden, dados reais, `outputs/` ou split de teste.
- Estado: em andamento.

### Comando 8.1 — Uma atualização DPO e recarga do adapter

```bash
cd ~/vsg-smoke
umask 077
export HF_HOME="$HOME/.cache/vsg-hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

nice -n 10 .venv/bin/python - <<'PY'
import gc
import math
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
sft_dir = Path("artifacts/sft-smoke-v1")
run_dir = Path("artifacts/dpo-smoke-v1")

if not (sft_dir / "adapter_model.safetensors").is_file():
    raise SystemExit("STOP: adapter SFT ausente")
if run_dir.exists():
    raise SystemExit(f"STOP: {run_dir} ja existe; nao sobrescrevendo")

free_bytes, _ = torch.cuda.mem_get_info()
if free_bytes < 6 * 1024**3:
    raise SystemExit("STOP: menos de 6 GiB livres na GPU")

records = [
    {
        "prompt": [{"role": "user", "content": "Classifique: Que dia bonito."}],
        "chosen": [{"role": "assistant", "content": '{"decision":"non_offensive"}'}],
        "rejected": [{"role": "assistant", "content": '{"decision":"offensive"}'}],
    },
    {
        "prompt": [{"role": "user", "content": "Classifique: Voce e um idiota."}],
        "chosen": [{"role": "assistant", "content": '{"decision":"offensive"}'}],
        "rejected": [{"role": "assistant", "content": '{"decision":"non_offensive"}'}],
    },
    {
        "prompt": [{"role": "user", "content": "Classifique: Obrigado pela ajuda."}],
        "chosen": [{"role": "assistant", "content": '{"decision":"non_offensive"}'}],
        "rejected": [{"role": "assistant", "content": '{"decision":"offensive"}'}],
    },
    {
        "prompt": [{"role": "user", "content": "Classifique: Cala a boca, imbecil."}],
        "chosen": [{"role": "assistant", "content": '{"decision":"offensive"}'}],
        "rejected": [{"role": "assistant", "content": '{"decision":"non_offensive"}'}],
    },
]
dataset = Dataset.from_list(records)

quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.padding_side = "left"

base = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization,
    device_map={"": 0},
    dtype=torch.bfloat16,
)
base.config.use_cache = False
base = prepare_model_for_kbit_training(
    base,
    use_gradient_checkpointing=True,
)
policy = PeftModel.from_pretrained(base, sft_dir, is_trainable=True)
policy.print_trainable_parameters()

trainer = DPOTrainer(
    model=policy,
    ref_model=None,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=DPOConfig(
        output_dir=str(run_dir),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-5,
        beta=0.1,
        max_length=256,
        precompute_ref_log_probs=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
        disable_tqdm=True,
        seed=42,
    ),
)

torch.cuda.reset_peak_memory_stats()
result = trainer.train()
loss = float(result.training_loss)
if not math.isfinite(loss):
    raise RuntimeError(f"loss nao finita: {loss}")

trainer.save_model(run_dir)
tokenizer.save_pretrained(run_dir)
peak_mib = torch.cuda.max_memory_allocated() / 1024**2
print("dpo_train_loss:", round(loss, 6))
print("peak_vram_mib:", round(peak_mib, 1))

del result, trainer, policy, base
gc.collect()
torch.cuda.empty_cache()

base = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization,
    device_map={"": 0},
    dtype=torch.bfloat16,
)
adapter = PeftModel.from_pretrained(base, run_dir, is_trainable=False)
print("dpo_adapter_reload: ok")
print("artifact_files:", sorted(p.name for p in run_dir.iterdir()))

del adapter, base
gc.collect()
torch.cuda.empty_cache()
print("final_vram_mib:", round(torch.cuda.memory_allocated() / 1024**2, 1))
PY

du -sh artifacts/dpo-smoke-v1
```

- Critério de sucesso: loss DPO finita, `dpo_adapter_reload: ok`, pico abaixo
  da VRAM disponível e artefato contendo pesos e configuração do adapter.
- Condição de parada: OOM, loss não finita, falha ao carregar o SFT, salvar ou
  recarregar o DPO, ou surgimento de carga alheia na GPU.
- Resultado atual: aceito. Uma atualização terminou com loss `0,693147`, pico
  de 859,6 MiB e adapter DPO recarregado com sucesso. O artefato ocupa 41 MB e
  contém pesos, configuração e a cópia `ref` da referência. A loss próxima de
  `ln(2)` e as recompensas inicialmente zeradas são coerentes com política e
  referência idênticas antes da primeira atualização. Os 536,3 MiB foram
  medidos ainda dentro do processo; o retorno ao prompt encerrou seu contexto
  CUDA.

## Configuração aceita para o smoke

```text
checkpoint: Qwen/Qwen2.5-0.5B-Instruct
quantização: QLoRA 4-bit NF4
sequência inicial: 256 tokens
batch por dispositivo: 1
gradient checkpointing: habilitado
passos iniciais: 1 a 3
dataloader workers: 0
```

Essa configuração valida integração e memória. Ela não substitui o futuro
experimento com checkpoint e GPU dimensionados para a matriz científica.
