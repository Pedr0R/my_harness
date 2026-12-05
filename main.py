from __future__ import annotations

import argparse
import importlib
import pathlib
import re
import sys
from typing import TYPE_CHECKING, Any, TextIO

from session import (
    DEFAULT_SESSIONS_DIR,
    SESSION_ID_RE,
    generate_session_id,
    list_saved_sessions,
    resolve_default_sessions_dir,
    resolve_session_path,
    resolve_session_target,
    restore_session_data as _restore_session_data,
    validate_session_id,
)

if TYPE_CHECKING:
    from agent import Agent, AgentEvent, ApprovalDecision
    from guardrails import GuardrailsConfig


_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "Agent": ("agent", "Agent"),
    "AgentEvent": ("agent", "AgentEvent"),
    "AgentLimitError": ("agent", "AgentLimitError"),
    "ApprovalAction": ("agent", "ApprovalAction"),
    "ApprovalDecision": ("agent", "ApprovalDecision"),
    "EventType": ("agent", "EventType"),
    "discover_context": ("agent", "discover_context"),
    "GuardrailsConfig": ("guardrails", "GuardrailsConfig"),
    "build_guardrails": ("guardrails", "build_guardrails"),
    "get_provider": ("providers", "get_provider"),
    "load_runtime_env": ("providers.env", "load_runtime_env"),
    "TOOL_SCHEMAS": ("tools", "TOOL_SCHEMAS"),
    "build_tools": ("tools", "build_tools"),
    "_find_git_repo": ("workspace", "_find_git_repo"),
}


def __getattr__(name: str) -> Any:
    """Resolve módulos pesados sob demanda para manter boot rápido da CLI."""
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def _attr(name: str) -> Any:
    if name in globals():
        return globals()[name]
    return __getattr__(name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "DEFAULT_SESSIONS_DIR",
    "GUARDRAIL_CHOICES",
    "SESSION_ID_RE",
    "TerminalStreamRenderer",
    "build_guardrails_config",
    "cli",
    "create_approval_prompt",
    "format_approval_prompt",
    "generate_session_id",
    "list_saved_sessions",
    "parse_approval_response",
    "parse_args",
    "resolve_default_sessions_dir",
    "resolve_session_path",
    "resolve_session_target",
    "terminal_chat",
    "validate_session_id",
]

GUARDRAIL_CHOICES = (
    "path_sandboxing",
    "command_safety",
    "secrets_redaction",
    "loop_detection",
    "all",
)

EXIT_COMMANDS = frozenset({"exit", "sair", "quit", "q"})

_APPROVAL_RESPONSE_MAP: dict[str, str] = {
    "": "reject",
    "n": "reject",
    "nao": "reject",
    "não": "reject",
    "no": "reject",
    "s": "approve",
    "sim": "approve",
    "y": "approve",
    "yes": "approve",
    "a": "approve_all",
    "all": "approve_all",
    "sempre": "approve_all",
    "todos": "approve_all",
}

_AUTO_APPROVE_VALUES: dict[str, bool] = {
    "on": True,
    "true": True,
    "s": True,
    "sim": True,
    "1": True,
    "off": False,
    "false": False,
    "n": False,
    "nao": False,
    "não": False,
    "0": False,
}


def _format_preview(value: Any, max_preview: int = 120) -> str:
    cleaned = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    if len(cleaned) <= max_preview:
        return cleaned
    if max_preview <= 3:
        return cleaned[:max_preview] + "..."
    return cleaned[: max_preview - 3] + "..."


def _format_tool_event_args(tool_name: str, args: dict[str, Any], max_preview: int = 80) -> str:
    if tool_name == "bash":
        return _format_preview(args.get("cmd", ""), max_preview)
    if tool_name in ("write_file", "search_replace", "read_file"):
        return _format_preview(args.get("path", ""), max_preview)
    pairs = ", ".join(f"{k}={_format_preview(v, max_preview)}" for k, v in args.items())
    return _format_preview(pairs, max_preview)


class TerminalStreamRenderer:
    """Renderiza eventos de Agent.run_stream em tempo real no terminal."""

    def __init__(
        self,
        stream: TextIO | None = None,
        max_preview: int = 80,
        *,
        show_agent_name: bool = False,
    ) -> None:
        self._stream: TextIO = stream if stream is not None else sys.stdout
        self._max_preview = max_preview
        self._show_agent_name = show_agent_name
        self._in_text_block = False
        self._has_rendered_prefix = False
        self._seen_agents: set[str] = set()
        self._current_agent: str | None = None
        self.final_text = ""

    def _write(self, text: str) -> None:
        self._stream.write(text)
        self._stream.flush()

    def _use_agent_prefix(self) -> bool:
        return self._show_agent_name or len(self._seen_agents) > 1

    def _agent_tag(self, agent_name: str | None) -> str:
        return f"[{agent_name}]" if agent_name else "[Agente]"

    def handle(self, event: AgentEvent) -> None:
        event_type_cls = _attr("EventType")
        if event.agent_name:
            self._seen_agents.add(event.agent_name)
        multi_agent = self._use_agent_prefix()

        if event.type is event_type_cls.TOKEN:
            if not event.text:
                return
            if multi_agent:
                if not self._in_text_block or self._current_agent != event.agent_name:
                    if self._in_text_block:
                        self._write("\n")
                    self._write(f"\n{self._agent_tag(event.agent_name)}: ")
                    self._has_rendered_prefix = True
                    self._in_text_block = True
                    self._current_agent = event.agent_name
            elif not self._in_text_block:
                prefix = "\nAgente: " if not self._has_rendered_prefix else "\n"
                self._write(prefix)
                self._has_rendered_prefix = True
                self._in_text_block = True
                self._current_agent = event.agent_name
            else:
                self._current_agent = event.agent_name
            self._write(event.text)
            return

        if event.type is event_type_cls.TOOL_START:
            if self._in_text_block:
                self._write("\n")
                self._in_text_block = False
            self._current_agent = event.agent_name
            tool_name = event.tool_name or "ferramenta"
            summary = _format_tool_event_args(
                tool_name,
                event.tool_args or {},
                max_preview=self._max_preview,
            )
            detail = f" ({summary})" if summary else ""
            if multi_agent:
                self._write(f"\n{self._agent_tag(event.agent_name)} [Executando ferramenta]: {tool_name}{detail}\n")
            else:
                self._write(f"\n[Executando ferramenta]: {tool_name}{detail}\n")
            return

        if event.type is event_type_cls.TOOL_END:
            self._current_agent = event.agent_name
            tool_name = event.tool_name or "ferramenta"
            raw_lines = (event.tool_output or "").splitlines()
            first_line = raw_lines[0] if raw_lines else ""
            preview = _format_preview(first_line, self._max_preview) if first_line else "ok"
            if multi_agent:
                self._write(f"{self._agent_tag(event.agent_name)} [Ferramenta concluída]: {tool_name} -> {preview}\n")
            else:
                self._write(f"[Ferramenta concluída]: {tool_name} -> {preview}\n")
            return

        if event.type is event_type_cls.FINAL:
            self.final_text = event.text
            if self._in_text_block:
                self._write("\n")
                self._in_text_block = False
            elif not self._has_rendered_prefix and event.text:
                if multi_agent:
                    self._write(f"\n{self._agent_tag(event.agent_name)}: {event.text}\n")
                else:
                    self._write(f"\nAgente: {event.text}\n")
                self._has_rendered_prefix = True
            self._current_agent = event.agent_name

    def finish_on_interrupt(self) -> None:
        """Fecha linha aberta se o streaming for interrompido antes do evento FINAL."""
        if self._in_text_block:
            self._write("\n")
            self._in_text_block = False


def format_approval_prompt(
    tool_name: str,
    args: dict[str, Any],
    max_preview: int = 120,
) -> str:
    """Formata o resumo da chamada de ferramenta para confirmação interativa no terminal."""
    if tool_name == "bash":
        preview = _format_preview(args.get("cmd", ""), max_preview)
        return f"Executar [bash: '{preview}']? (s/n/a): "
    if tool_name == "write_file":
        path_preview = _format_preview(args.get("path", ""), max_preview)
        raw_content = args.get("content", "")
        content_len = len(raw_content) if isinstance(raw_content, str) else len(str(raw_content))
        return f"Executar [write_file: '{path_preview}' ({content_len} chars)]? (s/n/a): "
    if tool_name == "search_replace":
        path_preview = _format_preview(args.get("path", ""), max_preview)
        return f"Executar [search_replace: '{path_preview}']? (s/n/a): "

    pairs = ", ".join(f"{k}={_format_preview(v, max_preview)}" for k, v in args.items())
    preview = _format_preview(pairs, max_preview)
    return f"Executar [{tool_name}: {preview}]? (s/n/a): "


def parse_approval_response(raw: str) -> ApprovalDecision | None:
    """Interpreta a resposta do usuário ('s'/'n'/'a') em ApprovalDecision ou None se inválida."""
    action_value = _APPROVAL_RESPONSE_MAP.get(raw.strip().lower())
    if action_value is None:
        return None
    action_cls = _attr("ApprovalAction")
    decision_cls = _attr("ApprovalDecision")
    return decision_cls(action=action_cls(action_value))


def create_approval_prompt(
    lock: Any | None = None,
    agent_name: str | None = None,
) -> Any:
    """Cria callback HitL serializado por `asyncio.Lock` com atribuição opcional de subagente."""
    import asyncio

    active_lock = lock if lock is not None else asyncio.Lock()

    async def _prompt(tool_name: str, args: dict[str, Any]) -> ApprovalDecision:
        header = f"[Aprovação][{agent_name}]" if agent_name else "[Aprovação]"
        prompt = format_approval_prompt(tool_name, args)
        async with active_lock:
            while True:
                try:
                    raw = await asyncio.to_thread(input, f"\n{header} {prompt}")
                except EOFError:
                    print(f"\n{header}: entrada encerrada (EOF); ação recusada.")
                    return _attr("ApprovalDecision")(_attr("ApprovalAction").REJECT)

                decision = parse_approval_response(raw)
                if decision is not None:
                    return decision
                print("Resposta inválida. Digite 's' (sim), 'n' (não) ou 'a' (aprovar todas na sessão).")

    _prompt.for_agent = lambda child_name: create_approval_prompt(  # type: ignore[attr-defined]
        lock=active_lock,
        agent_name=child_name,
    )
    _prompt.lock = active_lock  # type: ignore[attr-defined]
    return _prompt


async def _prompt_tool_approval(tool_name: str, args: dict[str, Any]) -> ApprovalDecision:
    """Solicita confirmação humana no terminal sem bloquear o event loop."""
    return await create_approval_prompt()(tool_name, args)


def _format_provider_error(exc: Exception) -> str:
    """Formata erros de API/provedor em uma mensagem concisa para o terminal."""
    text = str(exc)
    retry_match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?s)", text, flags=re.IGNORECASE)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        hint = (
            f" Aguarde ~{retry_match.group(1)} e tente novamente."
            if retry_match
            else " Aguarde alguns segundos e tente novamente."
        )
        return f"[Limite de requisições da API (429)]: cota temporariamente excedida.{hint}"
    first_line = text.splitlines()[0].strip() if text else type(exc).__name__
    return f"[Erro ao consultar o provedor]: {type(exc).__name__}: {first_line}"


def _get_package_version() -> str:
    """Resolve a versão instalada de my-harness com fallback local."""
    import importlib.metadata

    try:
        return importlib.metadata.version("my-harness")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0-dev"


class _VersionAction(argparse.Action):
    """Ação customizada para adiar importlib.metadata até --version ser solicitado."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str = "show program's version number and exit",
    ) -> None:
        super().__init__(option_strings=option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del namespace, values, option_string
        parser._print_message(f"myhns {_get_package_version()}\n", sys.stdout)
        parser.exit(0)


def _configure_utf8_streams() -> None:
    """Reconfigura stdout/stderr para UTF-8 quando suportado pelo terminal."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _format_provider_label(provider: Any) -> str:
    model_name = getattr(provider, "model_name", getattr(provider, "model", None))
    cls_name = type(provider).__name__
    return f"{cls_name} ({model_name})" if model_name else cls_name


def build_guardrails_config(
    disabled_guardrails: list[str] | None = None,
    root_dir: pathlib.Path | None = None,
) -> GuardrailsConfig:
    config = _attr("GuardrailsConfig").from_env()
    if root_dir is not None:
        config.root_dir = pathlib.Path(root_dir).resolve()
    disabled = set(disabled_guardrails or [])
    if "all" in disabled:
        config.path_sandboxing = False
        config.command_safety = False
        config.secrets_redaction = False
        config.loop_detection = False
    else:
        for name in disabled:
            if hasattr(config, name):
                setattr(config, name, False)
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat interativo no terminal com SWE-Agent.")
    parser.add_argument(
        "-V",
        "--version",
        action=_VersionAction,
    )
    parser.add_argument(
        "-C",
        "--cwd",
        dest="cwd",
        default=None,
        help="Diretório de trabalho alvo (padrão: diretório atual).",
    )
    parser.add_argument(
        "--env-file",
        dest="env_file",
        default=None,
        help="Arquivo .env explícito com variáveis e chaves de API.",
    )
    parser.add_argument(
        "-s",
        "--session",
        dest="session_id",
        default=None,
        help="ID da sessão existente para retomar a conversa.",
    )
    parser.add_argument(
        "--sessions-dir",
        default=None,
        help="Diretório de armazenamento das sessões (padrão: ~/.myhns/sessions/<workspace>).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Provedor de modelo (ex.: gemini, grok, openai, deepseek, ollama).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Nome do modelo a ser utilizado pelo provedor.",
    )
    parser.add_argument(
        "--disable-guardrail",
        action="append",
        choices=GUARDRAIL_CHOICES,
        default=[],
        help="Desabilita um guardrail específico (pode ser repetido; use 'all' para desabilitar todos).",
    )
    parser.add_argument(
        "--no-checkpoint",
        dest="checkpointing",
        action="store_false",
        default=True,
        help="Desabilita checkpoint automático de workspace e rollback em caso de falha.",
    )
    parser.add_argument(
        "-y",
        "--auto-approve",
        dest="auto_approve",
        action="store_true",
        default=False,
        help="Aprova automaticamente chamadas de ferramentas sem pedir confirmação interativa.",
    )
    parser.add_argument(
        "--no-stream",
        dest="streaming",
        action="store_false",
        default=True,
        help="Desabilita streaming em tempo real e exibe a resposta apenas ao concluir o turno.",
    )
    return parser.parse_args(argv)


def _print_banner(
    resumed: bool,
    session_data: dict[str, Any],
    agent: Agent,
    *,
    workspace_dir: pathlib.Path | None = None,
    checkpoint_status: str | None = None,
) -> None:
    print("=" * 60)
    print("🤖 Chat Interativo com SWE-Agent")
    if workspace_dir is not None:
        print(f"Workspace: {workspace_dir}")
    print(f"Provedor: {_format_provider_label(agent.model)}")
    if checkpoint_status is not None:
        print(f"Checkpoint Git: {checkpoint_status}")
    print("Comandos: digite 'exit' ou 'sair' para encerrar a conversa.")
    print("          digite 'memory' para visualizar a memória da sessão.")
    print("          digite '/load <session_id|last>' para carregar uma sessão salva.")
    print("          digite '/resume [session_id|last]' para retomar a última sessão salva.")
    print("          digite '/sessions' para listar as sessões salvas.")
    print("          digite '/undo' para desfazer as alterações do último turno.")
    print("          digite '/auto-approve [on|off]' para alternar aprovação automática.")
    if agent.auto_approve:
        print("Modo auto-approve ativo: ferramentas serão aprovadas automaticamente.")
    if resumed:
        interactions = len(session_data["history"]) // 2
        print(
            f"Sessão retomada: {session_data['session_id']} "
            f"({interactions} interações, {agent.n_turns} turnos internos)"
        )
    print("=" * 60 + "\n")


def _print_saved_sessions(sessions_path: pathlib.Path) -> None:
    saved = list_saved_sessions(sessions_path)
    print("\n[Sessões Salvas]:")
    if not saved:
        print(f"  Nenhuma sessão encontrada em {sessions_path}.")
    else:
        for entry in saved:
            if entry["valid"]:
                print(
                    f"  - {entry['session_id']} | "
                    f"interações: {entry['interactions']} | "
                    f"turnos: {entry['n_turns']} | "
                    f"atualizado em: {entry['updated_at']}"
                )
            else:
                print(f"  - {entry['session_id']} [arquivo inválido/corrompido]")
    print("-" * 60 + "\n")


def _print_session_memory(session_data: dict[str, Any], agent: Agent) -> None:
    print("\n[Memória da Sessão Atual]:")
    print(f"Sessão: {session_data['session_id']}")
    print(f"Total de turnos internos: {agent.n_turns}")
    print(f"Custo estimado: ${agent.cost:.4f}")
    print(f"Total de mensagens gravadas: {len(session_data['history'])}")
    for item in session_data["history"]:
        print(f"  - [{item['timestamp']}] {item['speaker'].upper()}: {item['text'][:80]}...")
    print("-" * 60 + "\n")


def _handle_undo_command(agent: Agent) -> None:
    result = agent.undo_last_turn()
    if result.ok:
        print(f"\n[Rollback]: {result.message}")
    else:
        print(f"\n[Rollback indisponível]: {result.message}")
    print("-" * 60 + "\n")


def _handle_auto_approve_command(raw_arg: str, agent: Agent) -> None:
    arg = raw_arg.strip().lower()
    if not arg:
        agent.auto_approve = not agent.auto_approve
    elif arg in _AUTO_APPROVE_VALUES:
        agent.auto_approve = _AUTO_APPROVE_VALUES[arg]
    else:
        print("\n[Uso]: /auto-approve [on|off]\n")
        return

    status = "ATIVADO (aprovação automática)" if agent.auto_approve else "DESATIVADO (confirmação manual)"
    print(f"\n[Auto-approve]: {status}")
    print("-" * 60 + "\n")


def _handle_load_command(
    raw_target: str,
    sessions_path: pathlib.Path,
    agent: Agent,
) -> tuple[dict[str, Any], pathlib.Path] | None:
    if not raw_target:
        print("\n[Uso]: /load <session_id|last> (digite '/sessions' para listar)\n")
        return None
    try:
        validated_id, target_file = resolve_session_target(sessions_path, raw_target)
        loaded = agent.load_from_file(target_file)
        restored_data = _restore_session_data(loaded, fallback_id=validated_id)
        interactions = len(restored_data["history"]) // 2
        print(
            f"\n[Sessão carregada]: {restored_data['session_id']} "
            f"(interações: {interactions}, turnos internos: {agent.n_turns}, "
            f"custo: ${agent.cost:.4f})"
        )
        print("-" * 60 + "\n")
        return restored_data, target_file
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[Erro ao carregar sessão]: {exc}\n")
        return None


async def terminal_chat(
    session_id: str | None = None,
    sessions_dir: str | pathlib.Path = DEFAULT_SESSIONS_DIR,
    disabled_guardrails: list[str] | None = None,
    checkpointing: bool = True,
    provider_name: str | None = None,
    model_name: str | None = None,
    auto_approve: bool = False,
    streaming: bool = True,
    workspace_dir: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    import asyncio
    import contextlib
    from datetime import datetime

    active_work_dir = (
        pathlib.Path(workspace_dir).resolve()
        if workspace_dir is not None
        else pathlib.Path.cwd().resolve()
    )
    provider_kwargs: dict[str, Any] = {"model": model_name} if model_name else {}
    provider = _attr("get_provider")(provider_name, **provider_kwargs)
    guardrails_config = build_guardrails_config(disabled_guardrails, root_dir=active_work_dir)
    discovered_ctx = _attr("discover_context")(active_work_dir)
    base_instructions = (
        "Você é um assistente de engenharia de software conciso e prestativo. "
        f"Mantenha o contexto das mensagens anteriores.\nWorkspace ativo: {active_work_dir}"
    )
    instructions = f"{base_instructions}\n\n{discovered_ctx}" if discovered_ctx else base_instructions
    approval_lock = asyncio.Lock()
    agent = _attr("Agent")(
        name="SWE-Agent",
        model=provider,
        instructions=instructions,
        guardrails=_attr("build_guardrails")(guardrails_config),
        tools=_attr("build_tools")(active_work_dir),
        tool_schemas=_attr("TOOL_SCHEMAS"),
        checkpointing=checkpointing,
        workspace_dir=active_work_dir,
        auto_approve=auto_approve,
        approval_callback=create_approval_prompt(lock=approval_lock),
    )

    if not checkpointing:
        checkpoint_status = "desabilitado (--no-checkpoint)"
    elif _attr("_find_git_repo")(active_work_dir) is not None:
        checkpoint_status = "ativo"
    else:
        checkpoint_status = "indisponível (diretório não-Git)"

    sessions_path = pathlib.Path(sessions_dir)
    resumed = False

    if session_id is not None:
        try:
            validated_id, current_file = resolve_session_target(sessions_path, session_id)
            loaded = agent.load_from_file(current_file)
            session_data = _restore_session_data(loaded, fallback_id=validated_id)
            resumed = True
        except (FileNotFoundError, ValueError) as exc:
            print(f"Erro ao carregar sessão '{session_id}': {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
    else:
        new_id = generate_session_id(sessions_path)
        now_iso = datetime.now().isoformat()
        _, current_file = resolve_session_path(sessions_path, new_id)
        session_data = {
            "session_id": new_id,
            "started_at": now_iso,
            "updated_at": now_iso,
            "history": [],
        }

    persisted_file: pathlib.Path | None = current_file if resumed else None

    def persist_session() -> pathlib.Path:
        nonlocal persisted_file
        session_data["updated_at"] = datetime.now().isoformat()
        persisted_file = agent.save_to_file(
            current_file,
            metadata={
                "session_id": session_data["session_id"],
                "started_at": session_data["started_at"],
                "updated_at": session_data["updated_at"],
                "history": session_data["history"],
            },
        )
        return persisted_file

    _print_banner(
        resumed,
        session_data,
        agent,
        workspace_dir=active_work_dir,
        checkpoint_status=checkpoint_status,
    )

    while True:
        try:
            user_input = await asyncio.to_thread(input, "Você: ")
            user_input = user_input.strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrando sessão via interrupção...")
            break

        if not user_input:
            continue

        lower_cmd = user_input.lower()
        if lower_cmd in EXIT_COMMANDS:
            print("\nEncerrando conversa...")
            break
        if lower_cmd == "/sessions":
            _print_saved_sessions(sessions_path)
            continue
        if lower_cmd in ("/load", "/resume") or lower_cmd.startswith(("/load ", "/resume ")):
            if lower_cmd.startswith("/resume"):
                raw_target = user_input[len("/resume") :].strip() or "last"
            else:
                raw_target = user_input[len("/load") :].strip()
            loaded_result = _handle_load_command(raw_target, sessions_path, agent)
            if loaded_result is not None:
                session_data, current_file = loaded_result
                persisted_file = current_file
            continue
        if lower_cmd in ("/undo", "/rollback"):
            _handle_undo_command(agent)
            continue
        if lower_cmd == "/auto-approve" or lower_cmd.startswith("/auto-approve "):
            _handle_auto_approve_command(user_input[len("/auto-approve") :].strip(), agent)
            continue
        if lower_cmd == "memory":
            _print_session_memory(session_data, agent)
            continue

        prev_msg_count = len(agent.messages)
        prev_turns = agent.n_turns
        session_data["history"].append(
            {
                "speaker": "user",
                "text": user_input,
                "timestamp": datetime.now().isoformat(),
            }
        )

        print("\n[Agente pensando...]")
        renderer = TerminalStreamRenderer() if streaming else None
        try:
            if renderer is not None:
                async with contextlib.aclosing(agent.run_stream(user_input)) as events:
                    async for event in events:
                        renderer.handle(event)
                response = renderer.final_text
            else:
                response = await agent.run(user_input)
        except (_attr("AgentLimitError"), StopIteration) as exc:
            if renderer is not None:
                renderer.finish_on_interrupt()
            persist_session()
            print(f"\n[Limite atingido]: {exc}\n")
            continue
        except KeyboardInterrupt:
            if renderer is not None:
                renderer.finish_on_interrupt()
            if agent.n_turns == prev_turns:
                del agent.messages[prev_msg_count:]
                session_data["history"].pop()
            else:
                persist_session()
            print("\n[Interrompido pelo usuário]")
            if agent.last_rollback_message:
                print(f"\n[Rollback automático]: {agent.last_rollback_message}")
            print("-" * 60)
            continue
        except Exception as exc:
            if renderer is not None:
                renderer.finish_on_interrupt()
            if agent.n_turns == prev_turns:
                del agent.messages[prev_msg_count:]
                session_data["history"].pop()
            else:
                persist_session()
            print(f"\n{_format_provider_error(exc)}")
            if agent.last_rollback_message:
                print(f"\n[Rollback automático]: {agent.last_rollback_message}")
            print("-" * 60)
            continue

        session_data["history"].append(
            {
                "speaker": "agent",
                "text": response,
                "timestamp": datetime.now().isoformat(),
            }
        )
        persist_session()

        if renderer is None:
            print(f"\nAgente: {response}\n")
        else:
            print()
        print("-" * 60)

    session_data["ended_at"] = datetime.now().isoformat()
    session_data["total_interactions"] = len(session_data["history"]) // 2
    if session_data["history"] or persisted_file is not None:
        persist_session()
    session_data["raw_agent_memory"] = agent.get_session_memory()

    print("\n" + "=" * 60)
    print(f"Sessão finalizada: {session_data['session_id']}")
    print(f"Interações guardadas na memória: {session_data['total_interactions']}")
    if persisted_file is not None:
        print(f"Sessão salva em: {persisted_file}")
    print("=" * 60)

    return session_data


def cli(argv: list[str] | None = None) -> int:
    """Entrypoint síncrono da CLI global `myhns` e de `python main.py`."""
    _configure_utf8_streams()

    try:
        cli_args = parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 1

    if cli_args.cwd is not None:
        work_dir = pathlib.Path(cli_args.cwd).expanduser().resolve()
        if not work_dir.exists() or not work_dir.is_dir():
            print(
                f"Erro: diretório inválido em -C/--cwd: {cli_args.cwd}",
                file=sys.stderr,
            )
            return 1
    else:
        work_dir = pathlib.Path.cwd().resolve()

    try:
        _attr("load_runtime_env")(env_file=cli_args.env_file)
    except FileNotFoundError as exc:
        print(f"Erro ao carregar arquivo de ambiente: {exc}", file=sys.stderr)
        return 1

    sessions_dir: str | pathlib.Path = (
        cli_args.sessions_dir
        if cli_args.sessions_dir is not None
        else resolve_default_sessions_dir(work_dir)
    )

    import asyncio

    try:
        asyncio.run(
            terminal_chat(
                session_id=cli_args.session_id,
                sessions_dir=sessions_dir,
                disabled_guardrails=cli_args.disable_guardrail,
                checkpointing=cli_args.checkpointing,
                provider_name=cli_args.provider,
                model_name=cli_args.model,
                auto_approve=cli_args.auto_approve,
                streaming=cli_args.streaming,
                workspace_dir=work_dir,
            )
        )
    except KeyboardInterrupt:
        print("\nSessão interrompida pelo usuário.", file=sys.stderr)
        return 130
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 1
    except Exception as exc:
        print(
            f"{_format_provider_error(exc)}\n"
            "Verifique suas credenciais em ~/.myhns/.env, --env-file ou variáveis de ambiente.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
