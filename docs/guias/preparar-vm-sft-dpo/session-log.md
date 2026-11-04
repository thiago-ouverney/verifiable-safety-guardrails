# Registro de sessões

## 2026-11-04 11:44 America/Sao_Paulo — Preflight inicial da VM

- Solicitação: preparar ambiente para testes iniciais de SFT e DPO.
- Executor acordado: usuário executa na VM; Codex orienta e documenta.
- Resultado sanitizado: RTX 3050 com 8 GB de VRAM, driver 580.178.04, 125 GiB
  de RAM, 332 GB livres, Python 3.12.3 e Git 2.43.0.
- Decisão: hardware suficiente para smoke com QLoRA e modelo menor; não
  qualificado ainda para DPO com Qwen 3B/4B.
- Desvio: o clone falhou porque `github-personal` não está definido na VM.
  Os comandos seguintes falharam por ausência do diretório clonado; não houve
  instalação.
- Estimativa: original 2–4 horas; mantida, com baixa confiança até resolver o
  acesso SSH e medir downloads.
- Próxima ação: diagnosticar alias e chaves públicas sem expor segredos.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Estratégia para VM compartilhada

- Decisão do usuário: adequar o smoke à RTX 3050 e evitar configurar GitHub
  autenticado na máquina compartilhada.
- Decisão operacional: transferir snapshot mínimo com `rsync`; não enviar
  `.git`, `.env`, dados, outputs, ambientes ou caches.
- Configuração inicial: `Qwen/Qwen2.5-0.5B-Instruct`, QLoRA 4-bit, sequência
  256, batch 1, gradient checkpointing e no máximo três passos.
- Limite: o smoke testa o pipeline; o experimento científico continuará
  dependente de uma GPU maior.
- Próxima ação: validar `rsync`, ferramentas remotas e acesso público ao Hub.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Ferramentas remotas

- Alias operacional confirmado pelo usuário: `uff-delta`.
- Evidência sanitizada: `rsync` e `tmux` estão instalados; `uv` está ausente;
  Hugging Face respondeu HTTP 200 sem credenciais.
- Decisão: avançar com snapshot de aproximadamente 1,1 MB e instalar `uv`
  depois no espaço do usuário.
- Próxima ação: criar `~/vsg-smoke`, transferir a lista permitida e validar
  que segredos e dados não foram enviados.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Snapshot transferido

- Evidência sanitizada: aproximadamente 926 KB enviados para `~/vsg-smoke`;
  checagem final retornou `snapshot-sanitizado`.
- Desvio sem bloqueio: `src/verifiable_safety_guardrails.egg-info` também foi
  enviado. É metadado gerado, sem segredos, e será ignorado.
- Validação local: snapshot intencional tem cerca de 1,1 MB e não contém
  links simbólicos nos diretórios enviados.
- Decisão: aceitar o gate e instalar `uv` 0.9.5 no espaço do usuário.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Bootstrap do uv

- Evidência sanitizada: instalador oficial versionado colocou `uv` e `uvx` em
  `~/.local/bin`; `uv --version` retornou 0.9.5.
- Limitação: o instalador reportou que não havia checksums para verificar;
  transporte HTTPS e versão executada foram confirmados.
- Compatibilidade consultada: TRL 1.17.1 requer Python 3.11+, Torch 2.6+,
  Transformers 4.56.2+ e Datasets 4.7+; o lock atual usa Python 3.12, Torch
  2.8.0 e Transformers 4.57.6.
- Decisão: fixar `datasets==5.1.0`, `peft==0.21.2` e `trl==1.17.1` no extra
  `training` antes de instalar a VM.
- Próxima ação: atualizar `pyproject.toml` e `uv.lock` localmente sem sync.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Conflito de resolução

- Resultado: o resolvedor recusou `datasets==5.1.0` com `transformers<5` por
  requisitos incompatíveis de `huggingface-hub`.
- Verificação: o comando falho não deixou bloco `training` nem pacotes
  `datasets`, `peft` ou `trl` no lock; nenhum rollback foi necessário.
- Investigação: `datasets==5.0.1` requer `huggingface-hub>=0.25,<2`, satisfaz
  `trl>=4.7` e não possui a vulnerabilidade registrada para versões até 5.0.0.
- Decisão: usar `datasets==5.0.1` e marcar o extra de treino para Python 3.11+,
  preservando `requires-python>=3.10` para o restante do projeto.
- Estimativa: fase de ambiente revisada de 30–60 para 40–80 minutos; impacto
  total esperado de mais 10–20 minutos.
- Estado: aguardando nova resolução local.

## 2026-11-04 America/Sao_Paulo — Lock de treinamento resolvido

- Evidência sanitizada: `uv` resolveu 139 pacotes; extra `training` contém
  `datasets==5.0.1`, `peft==0.21.2` e `trl==1.17.1` com marcador Python 3.11+.
- Validação Codex: `uv lock --check` passou com cache temporário isolado;
  as três versões aparecem no lock; `git diff --check` passou.
- Observação: `rg` não existe no shell local do usuário, mas não é uma
  dependência do fluxo e não será instalado com `sudo`.
- Decisão: aceitar a declaração e sincronizar os dois arquivos por hash antes
  de baixar o ambiente na VM.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Lock sincronizado na VM

- Evidência: hashes SHA-256 de `pyproject.toml` e `uv.lock` coincidem entre
  origem e VM; o lock remoto resolveu 139 pacotes com CPython 3.12.3.
- Decisão: instalar somente extras `gpu` e `training` em `.venv` privada, com
  cache do usuário e prioridade de CPU reduzida.
- Impacto estimado: 6–10 GB de rede, 10–20 GB de disco e 10–45 minutos; nenhum
  uso de GPU ou download de modelo nesta etapa.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Instalação reportada

- Retorno do usuário: instalação concluída.
- Decisão: manter o gate em validação até confirmar tamanhos, versões,
  importações e disponibilidade CUDA dentro da `.venv`.
- Estado: aguardando evidência sanitizada.

## 2026-11-04 America/Sao_Paulo — Ambiente validado

- Evidência: todas as versões importadas coincidem com o lock; Torch identifica
  CUDA na RTX 3050, 7,66 GiB de VRAM e suporte BF16.
- Consumo: `.venv` 7,1 GB; cache `uv` 19 MB.
- Decisão: aceitar a instalação e avançar para carregamento anônimo de
  `Qwen/Qwen2.5-0.5B-Instruct` em NF4, condicionado à GPU ociosa.
- Estado: aguardando preflight de ociosidade da GPU.

## 2026-11-04 America/Sao_Paulo — GPU liberada para smoke

- Evidência: 35 MiB usados, 7.806 MiB livres, 0% de utilização e nenhum
  processo de computação listado.
- Decisão: avançar para download anônimo, carregamento NF4 e geração curta;
  descarregar o modelo ao final.
- Estado: aguardando usuário.

## 2026-11-04 America/Sao_Paulo — Carregamento QLoRA validado

- Evidência: `Qwen/Qwen2.5-0.5B-Instruct` carregou em NF4 e respondeu `OK`.
- Memória: footprint de 430,4 MiB, pico de 472,0 MiB e 8,1 MiB após limpeza.
- Cache privado: 954 MB em `~/.cache/vsg-hf`.
- Observação: o aviso sobre parâmetros de amostragem ignorados é inofensivo
  para a geração determinística usada no smoke.
- Decisão: aceitar o gate e executar uma única atualização SFT com quatro
  exemplos sintéticos, salvando e recarregando somente o adapter LoRA.
- Preflight de treino: 35 MiB usados, 7.806 MiB livres, 0% de utilização e
  nenhum processo de computação listado.
- Estado: liberado para uma atualização SFT sintética.

## 2026-11-04 America/Sao_Paulo — Smoke SFT validado

- Treino: uma atualização sobre quatro exemplos sintéticos; 4.399.104
  parâmetros treináveis (0,8826% do total).
- Evidência: loss `5,579105`, pico de 838,1 MiB e adapter recarregado com
  sucesso.
- Artefato: `artifacts/sft-smoke-v1`, 24 MB, incluindo pesos e configuração
  do adapter LoRA.
- Observação: a loss e a acurácia de tokens não representam qualidade devido
  à amostra sintética e ao único passo.
- Pendência operacional: confirmar por `nvidia-smi` que os 536,3 MiB medidos
  antes do encerramento do Python foram liberados pelo término do processo.
- Estado: SFT aceito; DPO ainda não iniciado.

## 2026-11-04 America/Sao_Paulo — GPU liberada após SFT

- Evidência: após o encerramento do Python, a GPU voltou a 35 MiB usados,
  7.806 MiB livres e 0% de utilização, sem processo de computação listado.
- Decisão: iniciar smoke DPO a partir do adapter SFT, com quatro pares
  sintéticos `chosen/rejected` e uma única atualização.
- Referência do smoke: cópia congelada do adapter SFT inicial, criada pelo
  `DPOTrainer` com `ref_model=None` e PEFT 0.21.2.
- Estado: liberado para uma atualização DPO sintética.

## 2026-11-04 America/Sao_Paulo — Smoke DPO validado

- Treino: uma atualização sobre quatro pares sintéticos `chosen/rejected`.
- Referência: cópia congelada do adapter SFT inicial, persistida em `ref/`.
- Evidência: loss `0,693147`, pico de 859,6 MiB e adapter DPO recarregado com
  sucesso.
- Interpretação: `ln(2)` e recompensas/margem inicialmente zeradas são
  esperadas no primeiro passo porque política e referência começam idênticas;
  não são métricas de qualidade deste conjunto sintético.
- Artefato: `artifacts/dpo-smoke-v1`, 41 MB.
- Memória: 536,3 MiB ainda apareciam antes do fim do interpretador; o processo
  encerrou e devolveu o prompt, fechando o contexto CUDA.
- Estado: preflight de SFT e DPO concluído; VM aprovada para smokes QLoRA com
  o checkpoint de 0,5B.
