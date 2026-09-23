# Ollama remoto com notebook local ou remoto

Este guia organiza a execução do `qwen2.5:3b-instruct-q4_K_M` em um servidor
Linux com GPU NVIDIA. O Ollama fica restrito a `127.0.0.1:11435`, sem expor uma
API sem autenticação para a rede.

Há dois fluxos possíveis:

```text
Desenvolvimento rápido: notebook local -> túnel SSH -> Ollama remoto -> GPU
Experimento completo:   notebook remoto ------------> Ollama remoto -> GPU
```

Para testes curtos, o primeiro fluxo evita copiar o ambiente do notebook. Para
execuções longas ou resultados finais, prefira executar o kernel do notebook no
servidor pelo Remote SSH: isso elimina a dependência de um túnel ativo durante
todo o lote.

## Conceitos: SSH, Ollama e portas TCP

### Conexão SSH

SSH é o protocolo usado para abrir um terminal criptografado no servidor. O
comando tem três informações principais:

```bash
ssh <USUARIO>@<ENDERECO-DO-SERVIDOR> -p <PORTA-SSH>
```

A porta informada por `-p` é a porta do serviço SSH. Ela não é a porta do
Ollama. Depois do login, comandos como `nvidia-smi` e `ollama serve` são
executados no servidor, não no computador local.

Um alias em `~/.ssh/config` simplifica a conexão e evita repetir esses dados:

```sshconfig
Host flechas1
    HostName <ENDERECO-DO-SERVIDOR>
    User <USUARIO>
    Port <PORTA-SSH>
    ServerAliveInterval 30
```

Com isso, a conexão passa a ser:

```bash
ssh flechas1
```

### Ollama e sua API HTTP

O Ollama possui duas partes:

1. `ollama serve` mantém um servidor HTTP ativo e gerencia modelos na CPU/GPU.
2. `ollama run`, o notebook ou outra aplicação envia solicitações para essa API.

Neste projeto, a API escuta em `127.0.0.1:11435`:

```text
127.0.0.1  = somente a própria máquina pode conectar diretamente
11435      = porta TCP escolhida para este processo Ollama
```

Usar `127.0.0.1` é importante porque a API local do Ollama não deve ser exposta
diretamente à internet. Uma única instância escuta em um endereço e uma porta;
se a porta estiver ocupada, escolha outra e use o mesmo número no servidor, no
túnel e no notebook.

Para listar os serviços Ollama e as portas conhecidas no servidor:

```bash
ss -ltnp | grep -E 'ollama|11434|11435'
```

### Ponte ou túnel SSH

Quando o notebook está no computador local, ele não pode acessar diretamente o
`127.0.0.1` do servidor. O encaminhamento local (`-L`) cria uma ponte
criptografada:

```bash
ssh -N -L 11435:127.0.0.1:11435 flechas1
```

A leitura do argumento é:

```text
11435 local -> conexão SSH -> 127.0.0.1:11435 no servidor
```

`-N` informa que essa conexão não precisa abrir um shell; ela existe apenas
para manter o túnel. Enquanto o comando estiver ativo, o notebook local acessa
`http://127.0.0.1:11435` como se o Ollama estivesse no próprio computador.

O túnel não inicia o Ollama. São necessários dois processos independentes:

```text
Servidor remoto: ollama serve
Computador local: túnel ssh -L
```

## Infraestrutura e modelo escolhidos

O fluxo foi planejado para uma NVIDIA GeForce RTX 3050 com 8 GB de VRAM. A GPU
é compartilhada, portanto sua disponibilidade deve ser conferida antes de uma
execução longa.

O modelo padrão é:

```text
qwen2.5:3b-instruct-q4_K_M
```

- `Qwen2.5`: família do modelo;
- `3b`: aproximadamente 3 bilhões de parâmetros;
- `instruct`: ajustado para seguir instruções;
- `Q4_K_M`: pesos quantizados em 4 bits, reduzindo memória e armazenamento.

Essa variante ocupa aproximadamente 1,9 GB em disco e é apropriada para saída
estruturada em JSON. Ela não exibe raciocínio explícito como os modelos Qwen3
com modo `thinking`; para o classificador, isso é desejável porque a resposta
deve conter somente o objeto JSON.

O Ollama está sendo executado diretamente no host. O Docker da máquina aceita
contêineres comuns, mas não possui o runtime NVIDIA configurado; por isso
`docker run --gpus all` não é usado neste fluxo.

## Variáveis do Makefile

Os comandos usam estes padrões:

```text
OLLAMA_PORT=11435
OLLAMA_MODEL=qwen2.5:3b-instruct-q4_K_M
OLLAMA_SESSION=delta-ollama
REMOTE_SSH=flechas1
```

Qualquer valor pode ser substituído na chamada, por exemplo:

```bash
make ollama-pull OLLAMA_MODEL=qwen3:1.7b
make ollama-tunnel REMOTE_SSH=meu-servidor
```

Use um alias no `~/.ssh/config` do computador local para não registrar IP,
usuário, porta ou credenciais no repositório:

```sshconfig
Host flechas1
    HostName <ENDERECO-DO-SERVIDOR>
    User <USUARIO>
    Port <PORTA-SSH>
```

## Primeira preparação no servidor

Entre no servidor e abra o projeto:

```bash
ssh flechas1
cd /caminho/para/verifiable-safety-guardrails
```

Confirme que a GPU e o espaço em disco estão disponíveis:

```bash
nvidia-smi
df -h "$HOME"
```

Se o Ollama ainda não estiver em `~/.local/bin/ollama`, instale sem `sudo`:

```bash
make ollama-install
```

O alvo requer Linux `x86_64`, `curl`, `tar` com `--zstd` e o descompactador
`zstd`. A instalação permanece na conta do usuário.

O comando equivalente, sem o atalho do Makefile, é:

```bash
mkdir -p "$HOME/.local"
curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst \
  | tar --zstd -x -C "$HOME/.local"
"$HOME/.local/bin/ollama" --version
```

Para disponibilizar o comando na sessão atual:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

O download dos arquivos do Ollama acontece uma vez. Os modelos são mantidos em
`~/.ollama` e permanecem disponíveis depois que o servidor é encerrado.

## Terminal remoto 1: servidor Ollama

Com `tmux` disponível, inicie o serviço em segundo plano:

```bash
make ollama-start
```

O comando retorna ao shell; não é preciso manter esse terminal aberto. Para
ver os logs ou entrar na sessão:

```bash
make ollama-logs
make ollama-attach
```

Ao usar `ollama-attach`, desconecte da sessão sem encerrar o servidor com
`Ctrl+B` e depois `D`.

Se o servidor não tiver `tmux`, mantenha um terminal dedicado aberto:

```bash
make ollama-serve
```

Os comandos diretos equivalentes são:

```bash
export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_HOST=127.0.0.1:11435
ollama serve
```

Ao iniciar pela primeira vez, o Ollama pode criar
`~/.ollama/id_ed25519`. Isso é normal. A chave privada não deve ser
compartilhada e não é a mesma chave usada para entrar no servidor por SSH.

## Terminal remoto 2: modelo e GPU

Na primeira execução, baixe o modelo quantizado:

```bash
make ollama-pull
```

Ou, usando o comando diretamente:

```bash
export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_HOST=http://127.0.0.1:11435
ollama pull qwen2.5:3b-instruct-q4_K_M
```

Faça uma chamada curta e confira a GPU:

```bash
make ollama-test
make ollama-status
```

Para uma conversa interativa:

```bash
make ollama-run
```

Sem o Makefile:

```bash
OLLAMA_HOST=http://127.0.0.1:11435 \
  ollama run qwen2.5:3b-instruct-q4_K_M
```

Digite uma mensagem e use `/bye` para sair. Também é possível testar a API sem
abrir uma conversa interativa:

```bash
curl http://127.0.0.1:11435/api/chat \
  -d '{
    "model": "qwen2.5:3b-instruct-q4_K_M",
    "stream": false,
    "messages": [
      {"role": "user", "content": "Responda somente: funcionando"}
    ]
  }'
```

Enquanto uma resposta é gerada, confira a GPU e os modelos carregados:

```bash
nvidia-smi
OLLAMA_HOST=http://127.0.0.1:11435 ollama ps
```

O modelo pode ser removido da VRAM depois de ficar ocioso; isso não apaga o
download. A próxima solicitação o carrega novamente.

O modelo padrão já é `Q4_K_M`; a opção `QUANTIZATION` do backend Hugging Face
não altera modelos executados pelo Ollama.

## Opção A: notebook local com túnel SSH

Esta opção mantém Python, notebook e dados no computador local. O modelo roda
na GPU remota.

No diretório local do projeto, abra um terminal exclusivo para o túnel:

```bash
make ollama-tunnel REMOTE_SSH=flechas1
```

O comando SSH direto equivalente é:

```bash
ssh -N -L 11435:127.0.0.1:11435 flechas1
```

O terminal ficará ocupado enquanto o túnel estiver ativo. Em outro terminal
local, valide a conexão:

```bash
curl http://127.0.0.1:11435/api/tags
```

Antes de criar o classificador, execute no notebook:

```python
import os

os.environ["OLLAMA_HOST"] = "http://127.0.0.1:11435"
```

Faça primeiro um teste isolado no notebook, sem executar o conjunto de dados:

```python
from ollama import Client

client = Client(host="http://127.0.0.1:11435")
response = client.chat(
    model="qwen2.5:3b-instruct-q4_K_M",
    messages=[
        {
            "role": "user",
            "content": "Responda somente com a palavra funcionando",
        }
    ],
)
print(response.message.content)
```

Se essa célula responder, o caminho completo está funcionando:

```text
notebook -> porta local -> túnel SSH -> Ollama remoto -> modelo -> GPU
```

Configure a execução real:

```python
RUN_LLM = True
PROVIDER = "ollama"
MODEL = "qwen2.5:3b-instruct-q4_K_M"
LLM_LIMIT = 2
QUANTIZATION = "4bit"  # ignorado pelo backend Ollama
```

Execute primeiro dois exemplos, depois aumente para 10, 50 e somente então para
o conjunto completo. Se o túnel SSH cair, chamadas em andamento falharão.

## Opção B: notebook remoto no mesmo servidor

Esta é a opção recomendada para o experimento completo. Use VS Code ou Cursor
com Remote SSH, abra o diretório remoto do projeto e selecione o kernel:

```text
/caminho/para/verifiable-safety-guardrails/.venv/bin/python
```

Prepare o ambiente remoto uma vez:

```bash
make setup
```

Não é necessário executar `make setup-gpu`: nesse fluxo, quem acessa CUDA é o
Ollama, enquanto o notebook conversa com ele por HTTP.

No notebook remoto, use a mesma configuração:

```python
import os

os.environ["OLLAMA_HOST"] = "http://127.0.0.1:11435"

RUN_LLM = True
PROVIDER = "ollama"
MODEL = "qwen2.5:3b-instruct-q4_K_M"
LLM_LIMIT = 2
QUANTIZATION = "4bit"
```

Não publique a porta do Jupyter nem a porta do Ollama. O Remote SSH encaminha a
interface necessária sem tornar esses serviços acessíveis pela rede.

Quando o kernel do notebook e o Ollama estão no mesmo servidor, não é necessário
criar o túnel `ssh -L`. O endereço `127.0.0.1:11435` já representa o mesmo host
para os dois processos. Essa opção é recomendada para execuções completas,
porque o experimento não falha se a conexão entre o computador e o servidor for
interrompida.

## Ordem de validação

1. Execute `make ollama-status` e confirme que a API responde.
2. Faça uma chamada de aquecimento com `make ollama-test`.
3. Rode o notebook com `LLM_LIMIT = 2`.
4. Verifique JSON, número de falhas e arquivo de saída.
5. Aumente para 10 e 50 exemplos.
6. Confira `nvidia-smi` antes de iniciar o conjunto completo.

A GPU é compartilhada. Não encerre processos que não pertençam ao seu usuário e
evite executar vários notebooks de inferência simultaneamente.

## Checklist da primeira execução

No servidor:

```text
[ ] SSH conecta corretamente
[ ] nvidia-smi mostra a RTX 3050
[ ] ~/.local/bin/ollama --version funciona
[ ] Ollama escuta em 127.0.0.1:11435
[ ] qwen2.5:3b-instruct-q4_K_M aparece em ollama list
[ ] curl /api/tags responde
[ ] uma pergunta simples gera resposta
[ ] nvidia-smi mostra o processo durante a geração
```

Para notebook local:

```text
[ ] o túnel SSH permanece aberto
[ ] curl local em 127.0.0.1:11435 responde
[ ] a célula com Client.chat responde
[ ] OLLAMA_HOST foi definido antes de build_classifier
```

Para notebook remoto:

```text
[ ] o projeto foi preparado com make setup
[ ] o kernel selecionado é .venv/bin/python do servidor
[ ] OLLAMA_HOST aponta para http://127.0.0.1:11435
[ ] o teste começa com LLM_LIMIT = 2
```

## Encerramento

Para encerrar apenas a sessão `tmux` criada pelo Makefile:

```bash
make ollama-stop
```

O modelo baixado permanece em `~/.ollama` para execuções futuras.

## Problemas comuns

### Porta ocupada

Escolha outra porta em todos os comandos:

```bash
make ollama-start OLLAMA_PORT=11436
make ollama-pull OLLAMA_PORT=11436
make ollama-tunnel OLLAMA_PORT=11436 LOCAL_OLLAMA_PORT=11436
```

Atualize também `OLLAMA_HOST` no notebook.

### API inacessível

No servidor, verifique:

```bash
make ollama-logs
curl http://127.0.0.1:11435/api/tags
```

Se a chamada funcionar no servidor, mas não no computador local, revise o
túnel SSH e o alias `REMOTE_SSH`.

### Modelo não usa GPU

Execute uma pergunta e, enquanto ela é processada, consulte:

```bash
make ollama-status
```

O modelo pode ser descarregado da memória após um período ocioso; faça uma nova
chamada antes de concluir que a GPU não foi utilizada.

### Falta de memória

Confirme a ocupação com `nvidia-smi`, mantenha uma solicitação por vez e evite
contextos muito grandes. Não interrompa processos de outros usuários.
