# My Harness

Um harness leve e modular para agentes autônomos de software (SWE Agents) em Python.

![Identidade visual do myhns no terminal](docs/assets/myhns-terminal-ui.png)

---

- **Provedores Desacoplados**: Troca simples entre **Google Gemini**, **Grok (xAI)**, **OpenAI**, **DeepSeek** e **Ollama**.
- **Fallback Automático**: Resiliência contra *rate limits* e indisponibilidade de APIs.
- **Ferramentas Nativas**:
  - `bash`: Execução de comandos no terminal.
  - `read_file`: Leitura de arquivos com offset e limite de linhas.
  - `write_file`: Criação e sobrescrita de arquivos.
  - `search_replace`: Substituição precisa de textos em arquivos.
  - `apply_patch`: Aplicação atômica de diff unificado (`---`/`+++`/`@@`) para criar, editar, renomear ou remover múltiplos arquivos em uma chamada.
  - `grep`: Busca de texto literal ou regex em arquivos e diretórios com filtro glob e limite de resultados.
  - `list_dir`: Listagem hierárquica de diretórios e arquivos com profundidade configurável (`max_depth`).
  - `find_files`: Busca recursiva de arquivos por padrão glob de nome ou caminho relativo.
  - `spawn_subagent`: Delegação de tarefas para subagentes isolados com orçamento compartilhado e suporte opcional a `git worktree`.
- **Chat Interativo no Terminal**: Conversação contínua com histórico e memória em array/dicionário.
- **Streaming em Tempo Real**: Emissão progressiva de tokens e eventos de execução de ferramentas (`Agent.run_stream`), com suporte nativo em Gemini e APIs compatíveis via SSE, fallback para provedores sem streaming e flag `--no-stream`.
- **Persistência de Sessões**: Salvamento automático após cada turno em `.sessions/<session_id>.json` e retomada via CLI (`--session`) ou comando `/load`.
- **Guardrails de Segurança**: Sandboxing de caminhos (`read_file`/`write_file`/`search_replace`/`apply_patch`/`grep`/`list_dir`/`find_files`), bloqueio de comandos destrutivos no `bash`, redação automática de segredos (`[REDACTED]`) e detecção de loops de ferramentas.
- **Confirmação Humana (HitL) e Permissões Persistentes**: Aprovação interativa antes de executar chamadas com efeito colateral (`bash`, `write_file`, `search_replace`, `apply_patch`), com regras granulares em `~/.myhns/settings.json` e `.myhns/settings.json`, modos nomeados (`default`, `acceptEdits`, `plan`, `auto`), salvamento rápido ao responder `a`, flag `--auto-approve` (`-y`) e comandos `/permissions` e `/auto-approve`.
- **Checkpoint de Workspace e Rollback Automático**: Snapshots isolados via Git (`GIT_INDEX_FILE` temporário, sem poluir `git stash` ou `.git/index`), rollback automático em caso de falha/interrupção no meio do turno e comando manual `/undo` (ou `/rollback`), preservando `.sessions/` e alterações prévias do usuário.
- **Compactação de Contexto**: Redução automática de mensagens para evitar estourar a janela de contexto.

---

## Estrutura do Projeto

```text
my_harness/
├── .env                # Chaves de API e configurações de ambiente
├── .sessions/          # Histórico persistido de sessões em JSON (ignorado no Git)
├── main.py             # Chat interativo e entrypoint CLI
├── headless.py         # Modo headless não interativo (myhns -p) com saída estruturada
├── ui.py               # Identidade visual do terminal em stdlib (temas, card e tool rail)
├── permissions.py      # Regras persistentes (settings.json) e modos de aprovação HitL
├── agent.py            # Loop de execução, compactação e limites do agente
├── session.py          # Persistência e validação de sessões em .sessions/
├── workspace.py        # Checkpoint/rollback via Git e política neutra de caminhos sensíveis
├── pyproject.toml      # Configuração do pytest e do linter ruff
├── tools/              # Ferramentas nativas desacopladas (ToolSpec, shell, files, search)
├── guardrails/         # Validação, sandboxing, redação de segredos e detecção de loop
├── tests/              # Suíte de testes unitários (pytest / unittest)
└── providers/          # Camada desacoplada de modelos
    ├── base.py         # Protocolos (ModelProvider, ModelResponse, ToolCall)
    ├── factory.py      # Fábrica de provedores (get_provider)
    ├── fallback.py     # Provedor com fallback resiliente
    ├── gemini.py       # Adaptador para Google Gemini
    └── openai_compat.py# Adaptador para APIs compatíveis com OpenAI (Grok, Ollama, etc.)
```

---

## Instalação

Pré-requisito: Python `>= 3.10`.

Instale o pacote em modo editável uma única vez para registrar o comando global `myhns` (ou utilize `pipx install -e .` / `uv tool install -e .`):

```bash
# A partir da raiz do repositório
cd /caminho/para/my_harness
pip install -e .

# Ou diretamente de qualquer diretório
pip install -e /caminho/para/my_harness
```

### Windows (PATH e instalação em modo de usuário)

Se o `pip` exibir `Defaulting to user installation because normal site-packages is not writeable`, o executável `myhns.exe` será instalado na pasta `Scripts` do usuário (`%APPDATA%\Python\Python3XX\Scripts`), que pode não estar no `PATH`.

Para incluir essa pasta automaticamente no `PATH` do usuário, execute no PowerShell e reabra o terminal:

```powershell
$scriptsDir = python -c "import sysconfig; print(sysconfig.get_path('scripts', 'nt_user'))"
$userPath = [string][Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$scriptsDir*") {
    $newPath = ($userPath.TrimEnd(';') + ";" + $scriptsDir).TrimStart(';')
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
}
```

Como alternativa, abra o terminal como Administrador e execute `pip install -e /caminho/para/my_harness` para gravar o executável na pasta global `Scripts` do Python.

### Verificar instalação

Em qualquer diretório do sistema, valide que o comando global está acessível:

```bash
myhns --version
myhns --help
```

## Configuração de Credenciais

Configure suas chaves de API em `~/.myhns/.env` (no Windows, `%USERPROFILE%\.myhns\.env`):

```env
GEMINI_API_KEY=sua_chave_gemini_aqui
# Opcionais:
# GROK_API_KEY=sua_chave_grok_aqui
# OPENAI_API_KEY=sua_chave_openai_aqui
```

Em instalações editáveis (`pip install -e`), caso `~/.myhns/.env` não exista ou não defina alguma variável, o `myhns` faz fallback para o `.env` da raiz de `my_harness`. Arquivos `.env` presentes dentro de projetos externos onde você executa o `myhns` são ignorados de propósito.

---

## Uso

Execute o chat interativo em qualquer diretório pelo comando global `myhns` (ou `python main.py` na raiz do repositório):

```bash
myhns
myhns --version
myhns -C /caminho/do/projeto
myhns --env-file /caminho/custom.env
```

Por padrão, as sessões do comando global são salvas fora do projeto alvo em `~/.myhns/sessions/<workspace>/` para não sujar o `git status`. Para usar um diretório específico, passe `--sessions-dir <caminho>` ou defina `MYHNS_SESSIONS_DIR`.

Para retomar uma sessão salva anteriormente (ou usar `last` para a mais recente):

```bash
myhns --session session_20261119_220000
myhns --session last
```

Opcionalmente, você pode escolher o provedor/modelo, informar outro diretório de sessões com `--sessions-dir <caminho>` ou desabilitar guardrails específicos:

```bash
python main.py --provider ollama --model llama3.2
python main.py --disable-guardrail loop_detection
python main.py --disable-guardrail all
python main.py --no-checkpoint
python main.py --auto-approve
python main.py --approval-mode acceptEdits
python main.py --allow "bash(pytest*)" --deny "bash(curl *)"
python main.py --no-stream
python main.py --theme light
python main.py --plain
```

Em terminais interativos (TTY), o tema padrão é `dark` (lilás pastel) e a preferência selecionada via `/theme` fica salva em `~/.myhns/config.json`. Para desativar cores ANSI e molduras Unicode, use `--plain` (`--no-color`) ou defina `NO_COLOR=1`.

Também é possível controlar cada guardrail via variáveis de ambiente (`GUARDRAIL_PATH_SANDBOXING`, `GUARDRAIL_COMMAND_SAFETY`, `GUARDRAIL_SECRETS_REDACTION`, `GUARDRAIL_LOOP_DETECTION`) com `true`/`false`.

### Modo Headless (`myhns -p`)

Para scripts, CI e pipelines sem terminal interativo, execute um único prompt com `-p`/`--print`:

```bash
myhns -p "Explique a arquitetura do projeto"
echo "Crie um resumo de README.md" | myhns -p --output-format json
myhns -p "Corrija os testes" --auto-approve --output-format stream-json --max-turns 10 --max-cost 0.50
myhns -p "Continue" --session last --output-format json
myhns -p "Crie notes.txt e confirme o conteúdo." --provider replay --model tests/fixtures/sample_tool_session.json --auto-approve --output-format json
```

- **Formatos de saída (`--output-format`)**:
  - `text` *(padrão)*: imprime apenas a resposta final do agente no `stdout`.
  - `json`: imprime um único objeto JSON contendo `result`, `session_id`, `turns`, `cost`, `tool_calls` e `error`.
  - `stream-json`: emite um evento `AgentEvent` JSON por linha (NDJSON) durante a execução.
- **Segurança sem TTY**: chamadas de ferramentas com efeito colateral (`bash`, `write_file`, `search_replace`, `apply_patch`) respeitam as regras persistentes em `~/.myhns/settings.json` e `.myhns/settings.json` e as flags `--approval-mode`, `--allow`, `--deny` e `--ask` (precedência CLI > projeto > usuário), sendo recusadas sem prompt quando exigem confirmação e `--auto-approve` (`-y`) não está ativo.
- **Códigos de saída**:
  - `0`: execução concluída com sucesso.
  - `1`: erro de execução, parâmetros inválidos, sessão ausente ou falha de provedor.
  - `2`: limite atingido (`--max-turns` ou `--max-cost`).
  - `3`: ação recusada por regra `deny`, modo `plan` ou falta de aprovação no modo não interativo.

### Permissões Persistentes (`settings.json`) e Modos de Aprovação

O `myhns` carrega regras persistentes do usuário em `~/.myhns/settings.json` e do projeto em `.myhns/settings.json` com precedência **flags de CLI > projeto > usuário**:

```json
{
  "approval_mode": "default",
  "permissions": {
    "allow": [
      "bash(git status*)",
      "bash(pytest*)",
      "write_file(docs/**)",
      "read_file(**)"
    ],
    "ask": [
      "write_file(docs/secret.md)"
    ],
    "deny": [
      "bash(curl *)"
    ]
  }
}
```

- **Ordem de avaliação**: `deny` sempre vence, seguido pelo modo `plan` (somente leitura), depois `ask`, depois `allow` e, por fim, o modo ativo.
- **Modos disponíveis (`--approval-mode` ou `/permissions mode <modo>`)**:
  - `default`: pergunta confirmação em ferramentas com efeito colateral (`bash`, `write_file`, `search_replace`, `apply_patch`).
  - `acceptEdits`: aprova `write_file`, `search_replace` e `apply_patch` automaticamente e pergunta para `bash`.
  - `plan`: modo somente leitura (permite apenas `read_file`, `grep`, `list_dir` e `find_files`, bloqueando escritas e comandos).
  - `auto`: equivale a `--auto-approve` (respeitando regras `deny` e `ask`).
- **Salvar regra pelo prompt (`a`)**: ao responder `a` no prompt de confirmação, você pode salvar a regra sugerida (ex.: `bash(pytest*)`) no projeto (`.myhns/settings.json`), no usuário (`~/.myhns/settings.json`) ou apenas para a sessão atual.
- **Guardrails intactos**: `command_safety` e `path_sandboxing` continuam bloqueando comandos destrutivos e caminhos fora do workspace ou arquivos sensíveis mesmo quando permitidos por regras `allow` ou modo `auto`.
- **Tolerância a JSON inválido**: erros de sintaxe ou esquema inválido em `settings.json` exibem aviso claro sem derrubar a CLI.

### Interface Web e App Desktop Electron (`myhns web` / `desktop/`)

A interface visual usa React 19 + TypeScript (Vite) em `desktop/` compilada para `web_assets/`, compartilhada entre o servidor web local (`web_ui.py`) e o app desktop Electron.

Instale as dependências opcionais do backend web e execute no navegador:

```bash
pip install -e ".[web]"
myhns web --host 127.0.0.1 --port 8000
```

Para rodar o app desktop Electron (gerencia automaticamente o backend Python local e adiciona seletor nativo de pasta de workspace):

```bash
cd desktop
npm install
npm start
```

Em desenvolvimento com hot-reload do Vite:

```bash
cd desktop
npm run electron:dev
```

### Testes Unitários e Lint:

Instale as dependências de desenvolvimento (`pytest` e `ruff`) e execute a suíte (nenhuma chave de API é necessária):

```bash
pip install pytest ruff
pytest -v
ruff check .
```

Os testes também são compatíveis com `unittest` da biblioteca padrão:

```bash
python -m unittest discover -s tests -v
```

O workflow de CI no GitHub Actions (`.github/workflows/ci.yml`) executa automaticamente `pytest` na matriz Python 3.10–3.13, `ruff check .` e a análise estrutural do repositório em cada push e pull request.

### Comandos no Terminal:
- `exit` ou `sair` (também `quit` ou `q`): Encerra a conversa e exibe o resumo da sessão.
- `memory`: Exibe o histórico de mensagens gravado na memória da sessão atual.
- `/sessions`: Lista as sessões salvas em `.sessions/`.
- `/load <session_id|last>`: Carrega uma sessão existente (ou `last` para a mais recente) sem reiniciar o terminal.
- `/resume [session_id|last]`: Retoma a última sessão salva (padrão `last`) ou uma sessão específica pelo ID.
- `/undo` (ou `/rollback`): Desfaz as alterações de arquivos realizadas pelo último turno concluído usando o checkpoint mais recente.
- `/permissions [mode <default|acceptEdits|plan|auto>]`: Lista as regras efetivas de permissão com a origem de cada uma ou troca o modo de aprovação na sessão.
- `/auto-approve [on|off]`: Ativa, desativa ou alterna a aprovação automática de chamadas de ferramentas na sessão atual.
- `/theme [dark|light|colorblind|ansi|plain]`: Lista os temas disponíveis ou altera o tema visual do terminal, salvando a preferência em `~/.myhns/config.json`.

---

## Trocar provedor

No arquivo `main.py`:

```python
from providers import get_provider, FallbackProvider

# 1. Usar Gemini (padrão)
provider = get_provider("gemini", model="gemini-3.5-flash-lite")

# 2. Usar Grok (xAI)
# provider = get_provider("grok", model="grok-2-latest")

# 3. Usar Ollama local (sem gastar tokens)
# provider = get_provider("ollama", model="llama3.2")

# 4. Usar Fallback (tenta Grok; se falhar, usa Gemini)
# provider = FallbackProvider([
#     get_provider("grok"),
#     get_provider("gemini")
# ])
```
