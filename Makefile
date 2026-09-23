SHELL := /bin/bash

.DEFAULT_GOAL := help
.PHONY: help check-uv create-venv install install-gpu init-env setup setup-gpu \
	check-ollama ollama-install ollama-serve ollama-start ollama-stop ollama-logs \
	ollama-attach ollama-pull ollama-run ollama-test ollama-status ollama-tunnel \
	test lint format

VENV_NAME := .venv
PYTHON := $(VENV_NAME)/bin/python
UV ?= uv

OLLAMA_PORT ?= 11435
OLLAMA_BIND ?= 127.0.0.1:$(OLLAMA_PORT)
OLLAMA_URL ?= http://$(OLLAMA_BIND)
OLLAMA_MODEL ?= qwen2.5:3b-instruct-q4_K_M
OLLAMA_BIN ?= $(HOME)/.local/bin/ollama
OLLAMA_SESSION ?= delta-ollama
REMOTE_SSH ?= flechas1
LOCAL_OLLAMA_PORT ?= $(OLLAMA_PORT)

COLOR_RESET := \033[0m
COLOR_GREEN := \033[32m
COLOR_YELLOW := \033[33m

## Lista os comandos disponíveis
help:
	@printf "$(COLOR_YELLOW)\nVerifiable Safety Guardrails\n\n$(COLOR_RESET)"
	@awk '/^[a-zA-Z0-9_.-]+:/ { \
		helpMessage = match(lastLine, /^## (.*)/); \
		if (helpMessage) { \
			helpCommand = substr($$1, 1, index($$1, ":") - 1); \
			helpMessage = substr(lastLine, RSTART + 3, RLENGTH); \
			printf "$(COLOR_GREEN)  make %-14s$(COLOR_RESET) %s\n", helpCommand, helpMessage; \
		} \
	} \
	{ lastLine = $$0 }' $(MAKEFILE_LIST)
	@printf "\n"

## Confirma que o uv está instalado
check-uv:
	@command -v $(UV) >/dev/null 2>&1 || { \
		printf "uv não encontrado. Instale-o e execute 'make setup' novamente.\n"; \
		exit 1; \
	}

## Cria o ambiente virtual local, caso ainda não exista
create-venv: check-uv
	@if [ -x "$(PYTHON)" ]; then \
		printf "Ambiente virtual já existe em $(VENV_NAME).\n"; \
	else \
		printf "Criando ambiente virtual em $(VENV_NAME)...\n"; \
		$(UV) venv "$(VENV_NAME)" --allow-existing; \
	fi

## Sincroniza dependências de runtime, desenvolvimento e notebook
install: create-venv
	@$(UV) sync --extra dev --locked

## Instala também Transformers e quantização para uma GPU CUDA
install-gpu: create-venv
	@$(UV) sync --extra dev --extra gpu --locked

## Cria o .env a partir do exemplo sem sobrescrever valores existentes
init-env:
	@if [ -f .env ]; then \
		printf ".env já existe; arquivo preservado.\n"; \
	else \
		cp .env.example .env; \
		printf ".env criado a partir de .env.example.\n"; \
	fi

## Prepara o projeto completo para desenvolvimento local
setup: install init-env
	@printf "\nSetup concluído.\n"
	@printf "Ative o ambiente com: source $(VENV_NAME)/bin/activate\n"
	@printf "Use '--provider ollama' para Qwen local ou preencha OPENAI_API_KEY para GPT.\n"

## Prepara o ambiente de GPU no Runpod
setup-gpu: install-gpu init-env
	@$(PYTHON) -c 'import torch; assert torch.cuda.is_available(), "GPU CUDA não detectada"; print(f"GPU pronta: {torch.cuda.get_device_name(0)}")'
	@printf "Execute o notebook com PROVIDER='huggingface' e RUN_LLM=True.\n"

## Confirma que a instalação local do Ollama está disponível
check-ollama:
	@if [ ! -x "$(OLLAMA_BIN)" ]; then \
		printf "Ollama não encontrado em %s. Execute 'make ollama-install'.\n" "$(OLLAMA_BIN)"; \
		exit 1; \
	fi

## Instala o Ollama em ~/.local sem sudo (Linux x86_64)
ollama-install:
	@command -v curl >/dev/null 2>&1 || { printf "curl não encontrado.\n"; exit 1; }
	@tar --help 2>/dev/null | grep -q -- --zstd || { \
		printf "Este tar não suporta --zstd; instale o pacote zstd antes de continuar.\n"; \
		exit 1; \
	}
	@mkdir -p "$(HOME)/.local"
	@set -o pipefail; \
		curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | \
		tar --zstd -x -C "$(HOME)/.local"
	@"$(OLLAMA_BIN)" --version

## Executa o servidor Ollama no terminal atual
ollama-serve: check-ollama
	@printf "Ollama em %s; mantenha este terminal aberto.\n" "$(OLLAMA_URL)"
	@OLLAMA_HOST="$(OLLAMA_BIND)" "$(OLLAMA_BIN)" serve

## Inicia o servidor Ollama em uma sessão tmux persistente
ollama-start: check-ollama
	@command -v tmux >/dev/null 2>&1 || { \
		printf "tmux não encontrado; use 'make ollama-serve' em um terminal dedicado.\n"; \
		exit 1; \
	}
	@if tmux has-session -t "$(OLLAMA_SESSION)" 2>/dev/null; then \
		printf "A sessão tmux '%s' já existe.\n" "$(OLLAMA_SESSION)"; \
	else \
		tmux new-session -d -s "$(OLLAMA_SESSION)" \
			"env OLLAMA_HOST='$(OLLAMA_BIND)' '$(OLLAMA_BIN)' serve"; \
		printf "Ollama iniciado na sessão tmux '%s' em %s.\n" \
			"$(OLLAMA_SESSION)" "$(OLLAMA_URL)"; \
	fi

## Encerra somente a sessão tmux do Ollama criada por este Makefile
ollama-stop:
	@if tmux has-session -t "$(OLLAMA_SESSION)" 2>/dev/null; then \
		tmux kill-session -t "$(OLLAMA_SESSION)"; \
		printf "Sessão tmux '%s' encerrada.\n" "$(OLLAMA_SESSION)"; \
	else \
		printf "A sessão tmux '%s' não está ativa.\n" "$(OLLAMA_SESSION)"; \
	fi

## Mostra as últimas linhas do servidor Ollama no tmux
ollama-logs:
	@tmux capture-pane -p -t "$(OLLAMA_SESSION)" -S -100

## Anexa o terminal à sessão tmux do Ollama (Ctrl+B, D para sair)
ollama-attach:
	@tmux attach-session -t "$(OLLAMA_SESSION)"

## Baixa o modelo quantizado configurado em OLLAMA_MODEL
ollama-pull: check-ollama
	@OLLAMA_HOST="$(OLLAMA_URL)" "$(OLLAMA_BIN)" pull "$(OLLAMA_MODEL)"

## Abre uma conversa interativa com o modelo configurado
ollama-run: check-ollama
	@OLLAMA_HOST="$(OLLAMA_URL)" "$(OLLAMA_BIN)" run "$(OLLAMA_MODEL)"

## Envia uma solicitação curta para validar modelo e conexão
ollama-test: check-ollama
	@OLLAMA_HOST="$(OLLAMA_URL)" "$(OLLAMA_BIN)" run "$(OLLAMA_MODEL)" \
		"Responda somente com a palavra funcionando."

## Exibe conectividade, modelos carregados e uso da GPU
ollama-status: check-ollama
	@curl -fsS "$(OLLAMA_URL)/api/tags" >/dev/null && \
		printf "API Ollama acessível em %s.\n" "$(OLLAMA_URL)"
	@OLLAMA_HOST="$(OLLAMA_URL)" "$(OLLAMA_BIN)" ps
	@command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || \
		printf "nvidia-smi não está disponível neste host.\n"

## Abre no computador local o túnel SSH para o Ollama remoto
ollama-tunnel:
	@printf "Túnel local http://127.0.0.1:%s -> %s:%s.\n" \
		"$(LOCAL_OLLAMA_PORT)" "$(REMOTE_SSH)" "$(OLLAMA_PORT)"
	@ssh -N -L "$(LOCAL_OLLAMA_PORT):127.0.0.1:$(OLLAMA_PORT)" "$(REMOTE_SSH)"

## Executa a suíte de testes
test:
	@$(PYTHON) -m pytest

## Executa as verificações estáticas
lint:
	@$(PYTHON) -m ruff check .
	@$(PYTHON) -m ruff format --check .

## Formata o código e aplica correções seguras do Ruff
format:
	@$(PYTHON) -m ruff check --fix .
	@$(PYTHON) -m ruff format .
