from __future__ import annotations

import argparse
import importlib
import importlib.util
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
    from permissions import PermissionManager


_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "Agent": ("agent", "Agent"),
    "AgentEvent": ("agent", "AgentEvent"),
    "AgentLimitError": ("agent", "AgentLimitError"),
    "ApprovalAction": ("agent", "ApprovalAction"),
    "ApprovalDecision": ("agent", "ApprovalDecision"),
    "ApprovalMode": ("permissions", "ApprovalMode"),
    "EventType": ("agent", "EventType"),
    "discover_context": ("agent", "discover_context"),
    "GuardrailsConfig": ("guardrails", "GuardrailsConfig"),
    "build_guardrails": ("guardrails", "build_guardrails"),
    "PermissionEffect": ("permissions", "PermissionEffect"),
    "PermissionManager": ("permissions", "PermissionManager"),
    "load_permissions": ("permissions", "load_permissions"),
    "suggest_permission_rule": ("permissions", "suggest_permission_rule"),
    "ProviderInitError": ("runtime", "ProviderInitError"),
    "RuntimeOptions": ("runtime", "RuntimeOptions"),
    "apply_relative_budgets": ("runtime", "apply_relative_budgets"),
    "bootstrap_runtime": ("runtime", "bootstrap_runtime"),
    "validate_run_limits": ("runtime", "validate_run_limits"),
    "emit_headless_error": ("headless", "emit_headless_error"),
    "resolve_headless_prompt": ("headless", "resolve_headless_prompt"),
    "run_headless": ("headless", "run_headless"),
    "validate_headless_limits": ("headless", "validate_headless_limits"),
    "get_provider": ("providers", "get_provider"),
    "load_runtime_env": ("providers.env", "load_runtime_env"),
    "TOOL_SCHEMAS": ("tools", "TOOL_SCHEMAS"),
    "build_tools": ("tools", "build_tools"),
    "_find_git_repo": ("workspace", "_find_git_repo"),
}


def _load_sibling_module(module_name: str) -> Any:
    """Importa módulo irmão com fallback para instalações editáveis antigas."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        sibling_dir = pathlib.Path(__file__).resolve().parent
        missing_top = (exc.name or "").split(".", 1)[0]
        if missing_top and missing_top != module_name:
            has_missing_sibling = (
                (sibling_dir / f"{missing_top}.py").is_file()
                or (sibling_dir / missing_top).is_dir()
            )
            if not has_missing_sibling:
                raise
        module_path = sibling_dir / f"{module_name}.py"
        if not module_path.is_file():
            raise
        sibling_str = str(sibling_dir)
        if sibling_str not in sys.path:
            sys.path.insert(0, sibling_str)
        importlib.invalidate_caches()
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as retry_exc:
            retry_missing = (retry_exc.name or "").split(".", 1)[0]
            if retry_missing and retry_missing != module_name:
                raise
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(module_name, None)
                raise
            return module


def __getattr__(name: str) -> Any:
    """Resolve módulos pesados sob demanda para manter boot rápido da CLI."""
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(_load_sibling_module(module_name), attr_name)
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

_THEME_CHOICES = ("dark", "light", "colorblind", "ansi", "plain")
_APPROVAL_MODE_CHOICES = ("default", "acceptEdits", "plan", "auto")
_OUTPUT_FORMAT_CHOICES = ("text", "json", "stream-json")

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


def _format_apply_patch_summary(patch_value: Any, *, include_counts: bool, max_preview: int) -> str:
    raw_patch = patch_value if isinstance(patch_value, str) else str(patch_value)
    from tools.patch import summarize_patch

    summaries = summarize_patch(raw_patch)
    if not summaries:
        return _format_preview(raw_patch, max_preview)
    if include_counts:
        shown = [f"{s.kind} {s.path} (+{s.added}/-{s.removed})" for s in summaries[:5]]
        if len(summaries) > 5:
            shown.append(f"+{len(summaries) - 5} mais")
        return _format_preview(", ".join(shown), max_preview)
    noun = "arquivo" if len(summaries) == 1 else "arquivos"
    names = ", ".join(s.path for s in summaries[:4])
    if len(summaries) > 4:
        names += f", +{len(summaries) - 4}"
    return _format_preview(f"{len(summaries)} {noun}: {names}", max_preview)


def _format_tool_event_args(tool_name: str, args: dict[str, Any], max_preview: int = 80) -> str:
    if tool_name == "bash":
        return _format_preview(args.get("cmd", ""), max_preview)
    if tool_name in ("write_file", "search_replace", "read_file"):
        return _format_preview(args.get("path", ""), max_preview)
    if tool_name == "apply_patch":
        return _format_apply_patch_summary(args.get("patch", ""), include_counts=False, max_preview=max_preview)
    pairs = ", ".join(f"{k}={_format_preview(v, max_preview)}" for k, v in args.items())
    return _format_preview(pairs, max_preview)


class TerminalStreamRenderer:
    """Renderiza eventos de Agent.run_stream em tempo real no terminal.

    Com ``ui`` rico (TTY) usa a identidade visual do myhns; caso contrário mantém
    a saída textual legada, sem ANSI.
    """

    def __init__(
        self,
        stream: TextIO | None = None,
        max_preview: int = 80,
        *,
        show_agent_name: bool = False,
        ui: Any = None,
        spinner: Any = None,
    ) -> None:
        self._stream: TextIO = stream if stream is not None else sys.stdout
        self._max_preview = max_preview
        self._show_agent_name = show_agent_name
        self._in_text_block = False
        self._has_rendered_prefix = False
        self._seen_agents: set[str] = set()
        self._current_agent: str | None = None
        self._ui = ui if ui is not None and ui.rich else None
        self._spinner = spinner
        self.final_text = ""

    def _write(self, text: str) -> None:
        self._stream.write(text)
        self._stream.flush()

    def _use_agent_prefix(self) -> bool:
        return self._show_agent_name or len(self._seen_agents) > 1

    def _agent_tag(self, agent_name: str | None) -> str:
        return f"[{agent_name}]" if agent_name else "[Agente]"

    def _stop_spinner(self) -> None:
        if self._spinner is not None:
            self._spinner.stop()

    def _handle_rich(self, event: AgentEvent) -> None:
        ui = self._ui
        event_type_cls = _attr("EventType")
        self._stop_spinner()
        if event.agent_name:
            self._seen_agents.add(event.agent_name)
        agent_name = event.agent_name if self._use_agent_prefix() else None

        if event.type is event_type_cls.TOKEN:
            if not event.text:
                return
            if not self._in_text_block or (agent_name and self._current_agent != event.agent_name):
                if self._in_text_block:
                    self._write("\n")
                if self._has_rendered_prefix and self._current_agent == event.agent_name:
                    self._write("\n  ")
                else:
                    self._write(f"\n{ui.response_header(agent_name)}\n  ")
                self._has_rendered_prefix = True
                self._in_text_block = True
                self._current_agent = event.agent_name
            self._write(event.text.replace("\n", "\n  "))
            return

        if event.type is event_type_cls.TOOL_START:
            if self._in_text_block:
                self._write("\n")
                self._in_text_block = False
            self._current_agent = event.agent_name
            tool_name = event.tool_name or "ferramenta"
            summary = _format_tool_event_args(tool_name, event.tool_args or {}, max_preview=self._max_preview)
            self._write(f"\n{ui.render_tool_start(tool_name, summary, agent_name)}\n")
            return

        if event.type is event_type_cls.TOOL_END:
            self._current_agent = event.agent_name
            tool_name = event.tool_name or "ferramenta"
            raw_lines = (event.tool_output or "").splitlines()
            first_line = raw_lines[0] if raw_lines else ""
            preview = _format_preview(first_line, self._max_preview) if first_line else "ok"
            failed = first_line.lower().startswith(("erro", "error", "[erro"))
            self._write(f"{ui.render_tool_end(tool_name, preview, failed, agent_name)}\n")
            return

        if event.type is event_type_cls.FINAL:
            self.final_text = event.text
            if self._in_text_block:
                self._write("\n")
                self._in_text_block = False
            elif not self._has_rendered_prefix and event.text:
                body = event.text.replace("\n", "\n  ")
                self._write(f"\n{ui.response_header(agent_name)}\n  {body}\n")
                self._has_rendered_prefix = True
            self._current_agent = event.agent_name

    def handle(self, event: AgentEvent) -> None:
        if self._ui is not None:
            self._handle_rich(event)
            return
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
    if tool_name == "apply_patch":
        patch_preview = _format_apply_patch_summary(
            args.get("patch", ""), include_counts=True, max_preview=max_preview
        )
        return f"Executar [apply_patch: {patch_preview}]? (s/n/a): "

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
    ui: Any = None,
    spinner: Any = None,
    permission_manager: PermissionManager | None = None,
) -> Any:
    """Cria callback HitL serializado por `asyncio.Lock` com atribuição opcional de subagente."""
    import asyncio

    active_lock = lock if lock is not None else asyncio.Lock()
    active_permission_manager = permission_manager

    async def _prompt(tool_name: str, args: dict[str, Any]) -> ApprovalDecision:
        rich = ui is not None and ui.rich
        header = f"[Aprovação][{agent_name}]" if agent_name else "[Aprovação]"
        async with active_lock:
            if rich:
                if spinner is not None:
                    spinner.stop()
                ui.write("\n" + ui.render_approval_card(tool_name, args))
                who = f" {ui.paint(f'[{agent_name}]', 'brand_deep')}" if agent_name else ""
                input_prompt = f"  {ui.paint('Confirmar', 'warning', bold=True)}{who} [s/n/a]: "
            else:
                prompt = format_approval_prompt(tool_name, args)
                input_prompt = f"\n{header} {prompt}"
            while True:
                try:
                    raw = await asyncio.to_thread(input, input_prompt)
                except EOFError:
                    print(f"\n{header}: entrada encerrada (EOF); ação recusada.")
                    return _attr("ApprovalDecision")(_attr("ApprovalAction").REJECT)

                decision = parse_approval_response(raw)
                if decision is not None:
                    if (
                        decision.action is _attr("ApprovalAction").APPROVE_ALL
                        and permission_manager is not None
                    ):
                        suggested = _attr("suggest_permission_rule")(
                            tool_name,
                            args,
                            workspace_dir=permission_manager.workspace_dir,
                        )
                        save_prompt = (
                            f"Salvar regra persistente — sempre permitir '{suggested}'? "
                            "[p] projeto / [u] usuário / [n] apenas sessão: "
                        )
                        try:
                            save_raw = await asyncio.to_thread(input, save_prompt)
                        except EOFError:
                            save_raw = "n"
                        choice = save_raw.strip().lower()
                        scope: str | None = None
                        if choice in {"p", "projeto", "project", "s", "sim", "y", "yes"}:
                            scope = "project"
                        elif choice in {"u", "usuario", "usuário", "user"}:
                            scope = "user"
                        if scope is not None:
                            try:
                                saved_path = permission_manager.save_rule(
                                    suggested,
                                    _attr("PermissionEffect").ALLOW,
                                    scope=scope,
                                )
                                msg = f"Regra '{suggested}' salva em {saved_path}."
                                if rich:
                                    ui.write(ui.status("ok", msg))
                                else:
                                    print(f"[Permissões]: {msg}")
                            except (ValueError, OSError) as exc:
                                err_msg = f"Não foi possível salvar regra '{suggested}': {exc}"
                                if rich:
                                    ui.write(ui.status("error", err_msg))
                                else:
                                    print(f"[Permissões - erro]: {err_msg}")
                            return _attr("ApprovalDecision")(_attr("ApprovalAction").APPROVE)
                    return decision
                print("Resposta inválida. Digite 's' (sim), 'n' (não) ou 'a' (aprovar todas na sessão).")

    def _for_agent(
        child_name: str,
        permission_manager: PermissionManager | None = None,
    ) -> Any:
        return create_approval_prompt(
            lock=active_lock,
            agent_name=child_name,
            ui=ui,
            spinner=spinner,
            permission_manager=(
                permission_manager if permission_manager is not None else active_permission_manager
            ),
        )

    _prompt.for_agent = _for_agent  # type: ignore[attr-defined]
    _prompt.lock = active_lock  # type: ignore[attr-defined]
    return _prompt


async def _prompt_tool_approval(tool_name: str, args: dict[str, Any], ui: Any = None) -> ApprovalDecision:
    """Solicita confirmação humana no terminal sem bloquear o event loop."""
    return await create_approval_prompt(ui=ui)(tool_name, args)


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
    """Reconfigura stdin (não-TTY), stdout e stderr para UTF-8 quando suportado."""
    stdin_stream = sys.stdin
    if stdin_stream is not None:
        isatty = getattr(stdin_stream, "isatty", None)
        is_tty = bool(callable(isatty) and isatty())
        reconfigure_in = getattr(stdin_stream, "reconfigure", None)
        if not is_tty and callable(reconfigure_in):
            try:
                reconfigure_in(encoding="utf-8", errors="replace")
            except Exception:
                pass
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
    return _attr("GuardrailsConfig").from_env_with_disabled(
        disabled_guardrails,
        root_dir=root_dir,
    )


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
        "--approval-mode",
        dest="approval_mode",
        choices=_APPROVAL_MODE_CHOICES,
        default=None,
        help="Modo de aprovação de ferramentas (default, acceptEdits, plan, auto).",
    )
    parser.add_argument(
        "--allow",
        dest="allow_rules",
        action="append",
        default=[],
        help="Regra allow adicional via CLI (ex.: 'bash(pytest*)'). Pode ser repetida.",
    )
    parser.add_argument(
        "--deny",
        dest="deny_rules",
        action="append",
        default=[],
        help="Regra deny adicional via CLI (ex.: 'bash(curl *)'). Pode ser repetida.",
    )
    parser.add_argument(
        "--ask",
        dest="ask_rules",
        action="append",
        default=[],
        help="Regra ask adicional via CLI (ex.: 'write_file(README.md)'). Pode ser repetida.",
    )
    parser.add_argument(
        "--no-stream",
        dest="streaming",
        action="store_false",
        default=True,
        help="Desabilita streaming em tempo real e exibe a resposta apenas ao concluir o turno.",
    )
    parser.add_argument(
        "--theme",
        choices=_THEME_CHOICES,
        default=None,
        help="Tema visual do terminal (padrão: preferência salva em ~/.myhns/config.json ou 'dark').",
    )
    parser.add_argument(
        "--plain",
        "--no-color",
        dest="plain",
        action="store_true",
        default=False,
        help="Força saída em texto puro, sem cores ANSI nem molduras Unicode (equivale a NO_COLOR=1).",
    )
    parser.add_argument(
        "-p",
        "--print",
        dest="print_prompt",
        nargs="?",
        const="",
        default=None,
        help="Executa um único prompt em modo headless não interativo (aceita texto ou stdin via pipe).",
    )
    parser.add_argument(
        "--output-format",
        dest="output_format",
        choices=_OUTPUT_FORMAT_CHOICES,
        default="text",
        help="Formato de saída no modo headless: text, json ou stream-json (padrão: text).",
    )
    parser.add_argument(
        "--max-turns",
        dest="max_turns",
        type=int,
        default=None,
        help="Limite máximo de turnos do agente.",
    )
    parser.add_argument(
        "--max-cost",
        dest="max_cost",
        type=float,
        default=None,
        help="Limite máximo de custo estimado (em USD).",
    )
    return parser.parse_args(argv)


def _print_banner(
    resumed: bool,
    session_data: dict[str, Any],
    agent: Agent,
    *,
    workspace_dir: pathlib.Path | None = None,
    checkpoint_status: str | None = None,
    ui: Any = None,
) -> None:
    if ui is not None and ui.rich:
        _print_rich_banner(resumed, session_data, agent, workspace_dir, checkpoint_status, ui)
        return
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
    print("          digite '/permissions [mode ...]' para listar regras ou trocar o modo.")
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


def _print_rich_banner(
    resumed: bool,
    session_data: dict[str, Any],
    agent: Agent,
    workspace_dir: pathlib.Path | None,
    checkpoint_status: str | None,
    ui: Any,
) -> None:
    dot = ui.glyphs["dot"]
    sep = ui.glyphs["sep"]
    value_w = max(20, ui.width - 22)
    info: list[tuple[str, str]] = []
    if workspace_dir is not None:
        info.append(("Workspace", ui.shorten(str(workspace_dir), value_w)))
    info.append(("Provedor", _format_provider_label(agent.model)))
    if checkpoint_status is not None:
        active = checkpoint_status == "ativo"
        label = f"{dot} {checkpoint_status}" if active else f"{ui.glyphs['warn']} {checkpoint_status}"
        info.append(("Checkpoint", label))
    guardrails = list(getattr(agent, "guardrails", None) or [])
    perm_mgr = getattr(agent, "permission_manager", None)
    if perm_mgr is not None:
        approval = f"modo {perm_mgr.mode.value}"
    else:
        approval = "HitL auto" if agent.auto_approve else "HitL manual"
    info.append(("Guardrails", f"{dot} {len(guardrails)} ativos {sep} {approval}"))
    info.append(("Sessão", str(session_data["session_id"])))
    notes: list[str] = []
    if agent.auto_approve:
        notes.append(f"{ui.glyphs['warn']} Modo auto-approve ativo: ferramentas serão aprovadas automaticamente.")
    if resumed:
        interactions = len(session_data["history"]) // 2
        notes.append(f"Sessão retomada: {interactions} interações, {agent.n_turns} turnos internos")
    hint = f" {sep} ".join(
        ["/sessions", "/load", "/resume", "/undo", "/permissions", "/auto-approve", "/theme", "memory", "exit"]
    )
    ui.write(ui.render_banner(_get_package_version(), info, hint, notes=notes) + "\n")


def _print_saved_sessions(sessions_path: pathlib.Path, ui: Any = None) -> None:
    saved = list_saved_sessions(sessions_path)
    if ui is not None and ui.rich:
        rows: list[str] = []
        if not saved:
            rows.append(ui.paint(f"Nenhuma sessão encontrada em {sessions_path}.", "muted"))
        for entry in saved:
            if entry["valid"]:
                rows.append(
                    f"{ui.paint(entry['session_id'], 'brand')}  "
                    + ui.paint(
                        f"{entry['interactions']} interações · {entry['n_turns']} turnos · {entry['updated_at']}",
                        "muted",
                    )
                )
            else:
                rows.append(f"{entry['session_id']} " + ui.paint("[arquivo inválido/corrompido]", "error"))
        ui.write("\n" + ui.panel("Sessões salvas", rows) + "\n")
        return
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


def _print_session_memory(session_data: dict[str, Any], agent: Agent, ui: Any = None) -> None:
    if ui is not None and ui.rich:
        rows = [
            ui.kv_row("Sessão", str(session_data["session_id"]), 18),
            ui.kv_row("Turnos", str(agent.n_turns), 18),
            ui.kv_row("Custo est.", f"${agent.cost:.4f}", 18),
            ui.kv_row("Mensagens", str(len(session_data["history"])), 18),
        ]
        for item in session_data["history"]:
            speaker = item["speaker"].upper()
            token = "accent" if speaker == "USER" else "brand"
            text = _format_preview(item["text"], max(10, ui.width - 20))
            rows.append(ui.paint(f"{speaker:<5} ", token) + ui.paint(text, "muted"))
        ui.write("\n" + ui.panel("Memória da sessão", rows, token="brand") + "\n")
        return
    print("\n[Memória da Sessão Atual]:")
    print(f"Sessão: {session_data['session_id']}")
    print(f"Total de turnos internos: {agent.n_turns}")
    print(f"Custo estimado: ${agent.cost:.4f}")
    print(f"Total de mensagens gravadas: {len(session_data['history'])}")
    for item in session_data["history"]:
        print(f"  - [{item['timestamp']}] {item['speaker'].upper()}: {item['text'][:80]}...")
    print("-" * 60 + "\n")


def _handle_undo_command(agent: Agent, ui: Any = None) -> None:
    result = agent.undo_last_turn()
    if ui is not None and ui.rich:
        ui.write("\n" + ui.status("ok" if result.ok else "warn", f"Rollback: {result.message}") + "\n")
        return
    if result.ok:
        print(f"\n[Rollback]: {result.message}")
    else:
        print(f"\n[Rollback indisponível]: {result.message}")
    print("-" * 60 + "\n")


def _handle_auto_approve_command(raw_arg: str, agent: Agent, ui: Any = None) -> None:
    arg = raw_arg.strip().lower()
    if not arg:
        agent.auto_approve = not agent.auto_approve
    elif arg in _AUTO_APPROVE_VALUES:
        agent.auto_approve = _AUTO_APPROVE_VALUES[arg]
    else:
        if ui is not None and ui.rich:
            ui.write("\n" + ui.status("warn", "Uso: /auto-approve [on|off]") + "\n")
        else:
            print("\n[Uso]: /auto-approve [on|off]\n")
        return

    if getattr(agent, "permission_manager", None) is not None:
        target_mode = (
            _attr("ApprovalMode").AUTO if agent.auto_approve else _attr("ApprovalMode").DEFAULT
        )
        agent.permission_manager.set_mode(target_mode, source="session")

    status = "ATIVADO (aprovação automática)" if agent.auto_approve else "DESATIVADO (confirmação manual)"
    if ui is not None and ui.rich:
        ui.write("\n" + ui.status("warn" if agent.auto_approve else "ok", f"Auto-approve {status}") + "\n")
        return
    print(f"\n[Auto-approve]: {status}")
    print("-" * 60 + "\n")


def _load_ui_module() -> Any:
    """Importa `ui` via importlib, com fallback para o arquivo irmão em instalações editáveis antigas."""
    return _load_sibling_module("ui")


def _load_permissions_module() -> Any:
    """Importa `permissions` via importlib, com fallback para o arquivo irmão."""
    return _load_sibling_module("permissions")


def _handle_permissions_command(raw_arg: str, agent: Agent, ui: Any = None) -> None:
    """Lista as regras efetivas e suas origens ou altera o modo de aprovação na sessão."""
    rich = ui is not None and ui.rich
    manager = getattr(agent, "permission_manager", None)
    if manager is None:
        msg = "Gerenciador de permissões não configurado nesta sessão."
        if rich:
            ui.write("\n" + ui.status("warn", msg) + "\n")
        else:
            print(f"\n[Permissões]: {msg}\n")
        return

    arg = raw_arg.strip()
    if not arg:
        summary_lines = manager.format_summary()
        if rich:
            rows = [ui.paint(line, "text") for line in summary_lines]
            ui.write("\n" + ui.panel("Permissões efetivas", rows) + "\n")
            return
        print("\n[Permissões Efetivas]:")
        for line in summary_lines:
            print(f"  {line}")
        print("-" * 60 + "\n")
        return

    if arg.lower() == "mode" or arg.lower().startswith("mode "):
        mode_arg = arg[4:].strip()
        if not mode_arg:
            usage = f"Uso: /permissions mode <{'|'.join(_APPROVAL_MODE_CHOICES)}>"
            if rich:
                ui.write("\n" + ui.status("warn", usage) + "\n")
            else:
                print(f"\n[Uso]: {usage}\n")
            return
        try:
            new_mode = manager.set_mode(mode_arg, source="session")
        except ValueError as exc:
            if rich:
                ui.write("\n" + ui.status("warn", str(exc)) + "\n")
            else:
                print(f"\n[Permissões]: {exc}\n")
            return
        agent.auto_approve = new_mode is _attr("ApprovalMode").AUTO
        msg = f"Modo de aprovação alterado para '{new_mode.value}' (sessão)."
        if rich:
            ui.write("\n" + ui.status("ok", msg) + "\n")
        else:
            print(f"\n[Permissões]: {msg}\n")
        return

    usage = f"Uso: /permissions [mode <{'|'.join(_APPROVAL_MODE_CHOICES)}>]"
    if rich:
        ui.write("\n" + ui.status("warn", usage) + "\n")
    else:
        print(f"\n[Uso]: {usage}\n")


def _handle_theme_command(raw_arg: str, ui: Any, config_path: pathlib.Path | None = None) -> None:
    """Consulta ou troca o tema em tempo real e persiste em ~/.myhns/config.json."""
    ui_mod = _load_ui_module()
    arg = raw_arg.strip().lower()
    if not arg:
        ui.write("\n" + ui.render_theme_preview(ui.theme.name) + "\n")
        return
    if arg not in ui_mod.THEMES:
        ui.write("\n" + ui.status("warn", f"Tema inválido. Opções: {', '.join(ui_mod.THEME_NAMES)}") + "\n")
        return
    ui.set_theme(arg)
    saved = ui_mod.save_theme_preference(arg, config_path)
    suffix = "" if saved else " (não foi possível salvar a preferência)"
    ui.write("\n" + ui.status("ok", f"Tema alterado para {arg}{suffix}") + "\n")


def _handle_load_command(
    raw_target: str,
    sessions_path: pathlib.Path,
    agent: Agent,
    ui: Any = None,
) -> tuple[dict[str, Any], pathlib.Path] | None:
    rich = ui is not None and ui.rich
    if not raw_target:
        if rich:
            ui.write("\n" + ui.status("warn", "Uso: /load <session_id|last> (digite '/sessions' para listar)") + "\n")
        else:
            print("\n[Uso]: /load <session_id|last> (digite '/sessions' para listar)\n")
        return None
    try:
        validated_id, target_file = resolve_session_target(sessions_path, raw_target)
        loaded = agent.load_from_file(target_file)
        restored_data = _restore_session_data(loaded, fallback_id=validated_id)
        interactions = len(restored_data["history"]) // 2
        if rich:
            ui.write(
                "\n"
                + ui.status(
                    "ok",
                    f"Sessão carregada: {restored_data['session_id']} "
                    f"({interactions} interações, {agent.n_turns} turnos, ${agent.cost:.4f})",
                )
                + "\n"
            )
            return restored_data, target_file
        print(
            f"\n[Sessão carregada]: {restored_data['session_id']} "
            f"(interações: {interactions}, turnos internos: {agent.n_turns}, "
            f"custo: ${agent.cost:.4f})"
        )
        print("-" * 60 + "\n")
        return restored_data, target_file
    except (FileNotFoundError, ValueError) as exc:
        if rich:
            ui.write("\n" + ui.status("error", f"Erro ao carregar sessão: {exc}") + "\n")
        else:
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
    theme: str | None = None,
    plain: bool = False,
    approval_mode: str | None = None,
    allow_rules: list[str] | None = None,
    deny_rules: list[str] | None = None,
    ask_rules: list[str] | None = None,
    user_settings_path: str | pathlib.Path | None = None,
    project_settings_path: str | pathlib.Path | None = None,
    max_turns: int | None = None,
    max_cost: float | None = None,
    *,
    provider: Any = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    options: Any = None,
) -> dict[str, Any]:
    import asyncio
    import contextlib
    from datetime import datetime

    err_stream = sys.stderr if stderr is None else stderr

    if options is None:
        opts = _attr("RuntimeOptions")(
            workspace_dir=workspace_dir,
            provider_name=provider_name,
            model_name=model_name,
            provider=provider,
            disabled_guardrails=disabled_guardrails,
            checkpointing=checkpointing,
            auto_approve=auto_approve,
            approval_mode=approval_mode,
            allow_rules=allow_rules,
            deny_rules=deny_rules,
            ask_rules=ask_rules,
            user_settings_path=user_settings_path,
            project_settings_path=project_settings_path,
            session_id=session_id,
            sessions_dir=sessions_dir,
            max_turns=max_turns,
            max_cost=max_cost,
        )
    else:
        opts = options

    eff_session_id = session_id if session_id is not None else opts.session_id
    eff_sessions_dir = (
        sessions_dir
        if sessions_dir != DEFAULT_SESSIONS_DIR
        else (opts.sessions_dir if opts.sessions_dir is not None else DEFAULT_SESSIONS_DIR)
    )
    eff_checkpointing = opts.checkpointing
    eff_max_turns = max_turns if max_turns is not None else opts.max_turns
    eff_max_cost = max_cost if max_cost is not None else opts.max_cost

    with contextlib.ExitStack() as stack:
        if stdout is not None:
            stack.enter_context(contextlib.redirect_stdout(stdout))
        if stderr is not None:
            stack.enter_context(contextlib.redirect_stderr(stderr))

        ui_mod = _load_ui_module()
        ui = ui_mod.build_ui(stream=stdout, theme=theme, plain=plain)
        spinner = ui_mod.Spinner(ui)
        approval_lock = asyncio.Lock()

        try:
            assembled = _attr("bootstrap_runtime")(
                opts,
                agent_name="SWE-Agent",
                approval_callback_factory=lambda pm: create_approval_prompt(
                    lock=approval_lock,
                    ui=ui,
                    spinner=spinner,
                    permission_manager=pm,
                ),
                provider_factory=_attr("get_provider"),
                agent_cls=_attr("Agent"),
            )
        except _attr("ProviderInitError") as exc:
            raise (exc.__cause__ or exc) from None

        active_work_dir = assembled.workspace_dir
        agent = assembled.agent
        default_turns = agent.max_turns
        default_cost = agent.max_cost

        for perm_error in assembled.permission_errors:
            if ui.rich:
                ui.write(ui.status("warn", perm_error))
            else:
                print(f"[Aviso de permissões]: {perm_error}", file=err_stream)

        if not eff_checkpointing:
            checkpoint_status = "desabilitado (--no-checkpoint)"
        elif _attr("_find_git_repo")(active_work_dir) is not None:
            checkpoint_status = "ativo"
        else:
            checkpoint_status = "indisponível (diretório não-Git)"

        sessions_path = pathlib.Path(eff_sessions_dir)
        resumed = False

        if eff_session_id is not None:
            try:
                validated_id, current_file = resolve_session_target(sessions_path, eff_session_id)
                loaded = agent.load_from_file(current_file)
                session_data = _restore_session_data(loaded, fallback_id=validated_id)
                resumed = True
            except (FileNotFoundError, ValueError) as exc:
                print(f"Erro ao carregar sessão '{eff_session_id}': {exc}", file=err_stream)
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

        _attr("apply_relative_budgets")(
            agent,
            max_turns=eff_max_turns,
            max_cost=eff_max_cost,
            default_turns=default_turns,
            default_cost=default_cost,
        )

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
            ui=ui,
        )

        while True:
            try:
                if ui.rich:
                    ui.write("\n" + ui.divider())
                prompt_text = ui.format_prompt() if ui.rich else "Você: "
                user_input = await asyncio.to_thread(input, prompt_text)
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
                _print_saved_sessions(sessions_path, ui)
                continue
            if lower_cmd in ("/load", "/resume") or lower_cmd.startswith(("/load ", "/resume ")):
                if lower_cmd.startswith("/resume"):
                    raw_target = user_input[len("/resume") :].strip() or "last"
                else:
                    raw_target = user_input[len("/load") :].strip()
                loaded_result = _handle_load_command(raw_target, sessions_path, agent, ui)
                if loaded_result is not None:
                    session_data, current_file = loaded_result
                    persisted_file = current_file
                    _attr("apply_relative_budgets")(
                        agent,
                        max_turns=eff_max_turns,
                        max_cost=eff_max_cost,
                        default_turns=default_turns,
                        default_cost=default_cost,
                    )
                continue
            if lower_cmd in ("/undo", "/rollback"):
                _handle_undo_command(agent, ui)
                continue
            if lower_cmd == "/auto-approve" or lower_cmd.startswith("/auto-approve "):
                _handle_auto_approve_command(user_input[len("/auto-approve") :].strip(), agent, ui)
                continue
            if lower_cmd == "/permissions" or lower_cmd.startswith("/permissions "):
                _handle_permissions_command(user_input[len("/permissions") :].strip(), agent, ui)
                continue
            if lower_cmd == "/theme" or lower_cmd.startswith("/theme "):
                _handle_theme_command(user_input[len("/theme") :].strip(), ui)
                continue
            if lower_cmd == "memory":
                _print_session_memory(session_data, agent, ui)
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

            if ui.rich:
                spinner.start()
            else:
                print("\n[Agente pensando...]")
            renderer = TerminalStreamRenderer(stream=stdout, ui=ui, spinner=spinner) if streaming else None
            try:
                if renderer is not None:
                    async with contextlib.aclosing(agent.run_stream(user_input)) as events:
                        async for event in events:
                            renderer.handle(event)
                    response = renderer.final_text
                else:
                    response = await agent.run(user_input)
            except (_attr("AgentLimitError"), StopIteration) as exc:
                spinner.stop()
                if renderer is not None:
                    renderer.finish_on_interrupt()
                persist_session()
                if ui.rich:
                    ui.write("\n" + ui.status("warn", f"Limite atingido: {exc}") + "\n")
                else:
                    print(f"\n[Limite atingido]: {exc}\n")
                continue
            except KeyboardInterrupt:
                spinner.stop()
                if renderer is not None:
                    renderer.finish_on_interrupt()
                if agent.n_turns == prev_turns:
                    del agent.messages[prev_msg_count:]
                    session_data["history"].pop()
                else:
                    persist_session()
                if ui.rich:
                    ui.write("\n" + ui.status("warn", "Interrompido pelo usuário"))
                    if agent.last_rollback_message:
                        ui.write(ui.status("info", f"Rollback automático: {agent.last_rollback_message}"))
                    continue
                print("\n[Interrompido pelo usuário]")
                if agent.last_rollback_message:
                    print(f"\n[Rollback automático]: {agent.last_rollback_message}")
                print("-" * 60)
                continue
            except Exception as exc:
                spinner.stop()
                if renderer is not None:
                    renderer.finish_on_interrupt()
                if agent.n_turns == prev_turns:
                    del agent.messages[prev_msg_count:]
                    session_data["history"].pop()
                else:
                    persist_session()
                if ui.rich:
                    ui.write("\n" + ui.status("error", _format_provider_error(exc)))
                    if agent.last_rollback_message:
                        ui.write(ui.status("info", f"Rollback automático: {agent.last_rollback_message}"))
                    continue
                print(f"\n{_format_provider_error(exc)}")
                if agent.last_rollback_message:
                    print(f"\n[Rollback automático]: {agent.last_rollback_message}")
                print("-" * 60)
                continue
            finally:
                spinner.stop()

            session_data["history"].append(
                {
                    "speaker": "agent",
                    "text": response,
                    "timestamp": datetime.now().isoformat(),
                }
            )
            persist_session()

            if ui.rich:
                if renderer is None:
                    body = response.replace("\n", "\n  ")
                    ui.write(f"\n{ui.response_header()}\n  {body}")
                turns = agent.n_turns - prev_turns
                ui.write("\n" + ui.render_turn_footer(turns, agent.cost, checkpoint_ready=eff_checkpointing))
                continue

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

        if ui.rich:
            rows = [
                ui.kv_row("Sessão", str(session_data["session_id"]), 10),
                ui.kv_row(
                    "Resumo",
                    f"{session_data['total_interactions']} interações · {agent.n_turns} turnos internos "
                    f"· custo est. ${agent.cost:.4f}",
                    10,
                ),
            ]
            if persisted_file is not None:
                rows.append(ui.kv_row("Arquivo", ui.shorten(str(persisted_file), max(20, ui.width - 18)), 10))
            ui.write("\n" + ui.panel("Sessão finalizada", rows))
            return session_data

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

    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] == "web":
        try:
            web_mod = _load_sibling_module("web_ui")
            return int(web_mod.cli(raw_args[1:]))
        except ModuleNotFoundError as exc:
            missing = (exc.name or "").split(".", 1)[0]
            if missing not in {"fastapi", "uvicorn"}:
                text = str(exc)
                for dep in ("fastapi", "uvicorn"):
                    if dep in text:
                        missing = dep
                        break
            if missing in {"fastapi", "uvicorn"}:
                print(
                    f"Erro: dependência opcional '{missing}' não instalada para a interface web.\n"
                    'Instale com: pip install "my-harness[web]"',
                    file=sys.stderr,
                )
                return 1
            raise

    try:
        cli_args = parse_args(raw_args)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 1

    is_headless = cli_args.print_prompt is not None

    def _emit_cli_error(message: str) -> int:
        if is_headless:
            _attr("emit_headless_error")(
                message,
                output_format=cli_args.output_format,
                exit_code=1,
            )
        else:
            print(message, file=sys.stderr)
        return 1

    if cli_args.max_turns is not None or cli_args.max_cost is not None:
        try:
            _attr("validate_run_limits")(cli_args.max_turns, cli_args.max_cost)
        except ValueError as exc:
            return _emit_cli_error(f"Erro nos parâmetros: {exc}")

    if cli_args.cwd is not None:
        work_dir = pathlib.Path(cli_args.cwd).expanduser().resolve()
        if not work_dir.exists() or not work_dir.is_dir():
            return _emit_cli_error(f"Erro: diretório inválido em -C/--cwd: {cli_args.cwd}")
    else:
        work_dir = pathlib.Path.cwd().resolve()

    try:
        _attr("load_runtime_env")(env_file=cli_args.env_file)
    except FileNotFoundError as exc:
        return _emit_cli_error(f"Erro ao carregar arquivo de ambiente: {exc}")

    sessions_dir: str | pathlib.Path = (
        cli_args.sessions_dir
        if cli_args.sessions_dir is not None
        else resolve_default_sessions_dir(work_dir)
    )

    import asyncio

    if is_headless:
        try:
            prompt = _attr("resolve_headless_prompt")(cli_args.print_prompt or "")
        except ValueError as exc:
            return _emit_cli_error(str(exc))

        try:
            result = asyncio.run(
                _attr("run_headless")(
                    prompt,
                    output_format=cli_args.output_format,
                    session_id=cli_args.session_id,
                    sessions_dir=sessions_dir,
                    disabled_guardrails=cli_args.disable_guardrail,
                    checkpointing=cli_args.checkpointing,
                    provider_name=cli_args.provider,
                    model_name=cli_args.model,
                    auto_approve=cli_args.auto_approve,
                    workspace_dir=work_dir,
                    max_turns=cli_args.max_turns,
                    max_cost=cli_args.max_cost,
                    approval_mode=cli_args.approval_mode,
                    allow_rules=cli_args.allow_rules,
                    deny_rules=cli_args.deny_rules,
                    ask_rules=cli_args.ask_rules,
                )
            )
        except KeyboardInterrupt:
            print("\nSessão interrompida pelo usuário.", file=sys.stderr)
            return 130
        except Exception as exc:
            return _emit_cli_error(_format_provider_error(exc))
        return int(result.exit_code)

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
                theme=cli_args.theme,
                plain=cli_args.plain,
                approval_mode=cli_args.approval_mode,
                allow_rules=cli_args.allow_rules,
                deny_rules=cli_args.deny_rules,
                ask_rules=cli_args.ask_rules,
                max_turns=cli_args.max_turns,
                max_cost=cli_args.max_cost,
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
