# Runpod com GPU via SSH

Este fluxo abre o projeto diretamente no pod. O modelo e o notebook rodam na GPU
remota; nenhum servidor de inferência precisa ficar exposto na internet.

## 1. Criar a chave e o pod

Na máquina local, crie uma chave dedicada caso ainda não tenha uma:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/runpod_ed25519
```

Cadastre **somente** o conteúdo de `~/.ssh/runpod_ed25519.pub` em **Runpod >
Settings > SSH Public Keys** antes de iniciar o pod. Nunca envie a chave sem
`.pub`.

Crie um GPU Pod usando uma imagem oficial PyTorch, monte um volume persistente em
`/workspace` e exponha a porta `22` como **TCP**. No menu **Connect** do pod,
copie o comando de **SSH over exposed TCP**, semelhante a:

```bash
ssh root@203.0.113.10 -p 12345 -i ~/.ssh/runpod_ed25519
```

O IP e principalmente a porta externa são exemplos: copie sempre os valores do
pod atual. A porta pode mudar depois de parar e reiniciar o pod.

## 2. Configurar Remote SSH

Adicione a conexão mostrada pelo painel a `~/.ssh/config` local:

```sshconfig
Host runpod-vsg
    HostName 203.0.113.10
    User root
    Port 12345
    IdentityFile ~/.ssh/runpod_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 30
```

Teste com `ssh runpod-vsg`. No VS Code/Cursor, instale **Remote - SSH**, escolha
**Remote-SSH: Connect to Host...**, selecione `runpod-vsg` e abra
`/workspace/verifiable-safety-guardrails`.

## 3. Preparar o projeto no volume persistente

No terminal remoto:

```bash
cd /workspace
git clone <URL-DO-REPOSITORIO> verifiable-safety-guardrails
cd verifiable-safety-guardrails
make setup-gpu
source .venv/bin/activate
```

Se o repositório já existir, pule o `git clone`. Verifique a GPU antes de baixar
os pesos:

```bash
nvidia-smi
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

Para um modelo privado ou gated, coloque `HF_TOKEN` no `.env` remoto. Para um
modelo público como o padrão, deixe-o vazio. Os pesos são baixados do Hugging
Face na primeira execução e ficam no cache do pod; use um volume persistente
para não baixá-los novamente.

## 4. Rodar e avaliar

Abra `notebooks/verifiable_safety_guardrails.example.ipynb` no host remoto,
selecione o kernel `.venv/bin/python` e configure:

```python
RUN_LLM = True
PROVIDER = "huggingface"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
QUANTIZATION = "4bit"
LLM_LIMIT = 2
```

Rode primeiro dois exemplos. Depois aumente `LLM_LIMIT` ou use `None` para todo
o CSV. O notebook grava as predições e calcula as métricas em `outputs/`.

A mesma execução pela CLI é:

```bash
.venv/bin/vsg-classify \
  --provider huggingface \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --quantization 4bit \
  --input data/hate_speech_ptbr.csv \
  --output outputs/classifications-hf-4bit.csv

.venv/bin/vsg-evaluate \
  --input outputs/classifications-hf-4bit.csv \
  --output outputs/metrics-hf-4bit.json
```

Ao terminar, copie os artefatos necessários e pare o pod para interromper a
cobrança. Não versione `.env`, tokens, pesos ou os arquivos de `outputs/`.

## Problemas comuns

- `Permission denied (publickey)`: a chave pública não estava cadastrada quando
  o pod iniciou, ou `IdentityFile` aponta para outra chave.
- `Connection refused`: releia IP e porta no menu **Connect**, especialmente
  depois de reiniciar o pod.
- `GPU CUDA não detectada`: confirme que escolheu um GPU Pod e uma imagem
  PyTorch/CUDA.
- erro de memória: mantenha `4bit`, reduza o modelo ou escolha uma GPU com mais
  VRAM. `8bit` e `none` consomem progressivamente mais memória.
