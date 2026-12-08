"""Execução não interativa (modo headless ``myhns -p``) com saída estruturada."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime
import json
import math
import pathlib
import sys
from typing import Any, TextIO

from agent import (
    Agent,
    AgentEvent,
    AgentLimitError,
    ApprovalAction,
    ApprovalDecision,
    EventType,
    discover_context,
)
from guardrails import BaseGuardrail, GuardrailsConfig, build_guardrails, sanitize_with_guardrails
from permissions import (
    ApprovalMode,
    PermissionEffect,
    PermissionEvaluation,
    PermissionManager,
    load_permissions,
)
from providers import get_provider
from session import (
    DEFAULT_SESSIONS_DIR,
    generate_session_id,
    resolve_session_path,
    resolve_session_target,
    restore_session_data,
)
from tools import TOOL_SCHEMAS, build_tools


EXIT_SUCCESS = 0
EXIT_ERROR = 1
EXIT_LIMIT_REACHED = 2
EXIT_APPROVAL_DENIED = 3

OUTPUT_FORMATS: tuple[str, ...] = ("text", "json", "stream-json")


@dataclass(frozen=True)
class HeadlessResult:
    """Resultado consolidado de uma execução headless única."""

    exit_code: int
    result: str
    session_id: str | None
    turns: int
    cost: float
    tool_calls: list[dict[str, Any]]
    error: str | None = None
    persisted_file: pathlib.Path | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "result": self.result,
            "session_id": self.session_id,
            "turns": self.turns,
            "cost": self.cost,
            "tool_calls": self.tool_calls,
            "error": self.error,
        }


def validate_headless_limits(max_turns: int | None, max_cost: float | None) -> None:
    """Valida limites opcionais de turnos e custo antes da execução."""
    if max_turns is not None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError(f"--max-turns inválido ({max_turns!r}): informe um inteiro >= 1.")
    if max_cost is not None:
        if (
            isinstance(max_cost, bool)
            or not isinstance(max_cost, (int, float))
            or not math.isfinite(float(max_cost))
            or float(max_cost) <= 0
        ):
            raise ValueError(f"--max-cost inválido ({max_cost!r}): informe um valor numérico > 0.")


def _sanitize_tool_args(
    value: Any,
    guardrails: list[BaseGuardrail],
    tool_name: str,
) -> Any:
    """Redige segredos recursivamente em argumentos de ferramentas antes da serialização."""
    if not guardrails:
        return value
    if isinstance(value, str):
        return sanitize_with_guardrails(guardrails, tool_name, value)
    if isinstance(value, dict):
        return {k: _sanitize_tool_args(v, guardrails, tool_name) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_tool_args(item, guardrails, tool_name) for item in value]
    return value


def resolve_headless_prompt(prompt_arg: str, stdin_stream: TextIO | None = None) -> str:
    """Resolve o prompt de ``-p`` ou lê entrada via pipe (``stdin``) quando omitido ou ``-``."""
    arg_clean = prompt_arg.strip()
    if arg_clean and arg_clean != "-":
        return arg_clean

    stream = sys.stdin if stdin_stream is None else stdin_stream
    piped = ""
    if stream is not None:
        isatty = getattr(stream, "isatty", None)
        is_tty = bool(callable(isatty) and isatty())
        if not is_tty:
            piped = stream.read()

    piped_clean = piped.strip()
    if piped_clean:
        return piped_clean
    raise ValueError("Prompt vazio: informe o texto em -p/--print ou envie via pipe (stdin).")


def serialize_agent_event(
    event: AgentEvent,
    *,
    session_id: str | None = None,
    turns: int | None = None,
    cost: float | None = None,
    guardrails: list[BaseGuardrail] | None = None,
) -> dict[str, Any]:
    """Serializa um ``AgentEvent`` para NDJSON (``stream-json``)."""
    payload: dict[str, Any] = {"type": event.type.value}
    if session_id is not None:
        payload["session_id"] = session_id
    if event.agent_name is not None:
        payload["agent_name"] = event.agent_name

    if event.type in (EventType.TOKEN, EventType.FINAL):
        payload["text"] = event.text
    elif event.type is EventType.TOOL_START:
        payload["tool_name"] = event.tool_name
        raw_args = dict(event.tool_args) if event.tool_args is not None else {}
        payload["tool_args"] = (
            _sanitize_tool_args(raw_args, guardrails, event.tool_name or "")
            if guardrails
            else raw_args
        )
        if event.tool_call_id is not None:
            payload["tool_call_id"] = event.tool_call_id
    elif event.type is EventType.TOOL_END:
        payload["tool_name"] = event.tool_name
        payload["tool_output"] = event.tool_output
        if event.tool_call_id is not None:
            payload["tool_call_id"] = event.tool_call_id

    if event.type is EventType.FINAL:
        if turns is not None:
            payload["turns"] = turns
        if cost is not None:
            payload["cost"] = cost
    return payload


def emit_headless_error(
    message: str,
    *,
    output_format: str,
    exit_code: int = EXIT_ERROR,
    session_id: str | None = None,
    turns: int = 0,
    cost: float = 0.0,
    tool_calls: list[dict[str, Any]] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    """Emite erros no formato compatível com ``output_format``."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    if output_format == "json":
        payload = {
            "result": "",
            "session_id": session_id,
            "turns": turns,
            "cost": cost,
            "tool_calls": list(tool_calls or []),
            "error": message,
        }
        out_stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        out_stream.flush()
        return

    if output_format == "stream-json":
        payload = {
            "type": "error",
            "error": message,
            "exit_code": exit_code,
            "session_id": session_id,
            "turns": turns,
            "cost": cost,
        }
        out_stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        out_stream.flush()
        return

    err_stream.write(message.rstrip("\n") + "\n")
    err_stream.flush()


class _HeadlessPermissionManager(PermissionManager):
    """Extensão de PermissionManager que registra bloqueios por política (deny/plan)."""

    def __init__(
        self,
        *,
        policy_denied: list[str],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._policy_denied = policy_denied

    @classmethod
    def from_manager(
        cls,
        base: PermissionManager,
        policy_denied: list[str],
    ) -> _HeadlessPermissionManager:
        return cls(
            policy_denied=policy_denied,
            mode=base.mode,
            mode_source=base.mode_source,
            mode_origin_path=base.mode_origin_path,
            rules=base.rules,
            workspace_dir=base.workspace_dir,
            user_settings_path=base.user_settings_path,
            project_settings_path=base.project_settings_path,
            errors=base.errors,
            loaded_sources=base.loaded_sources,
            _parent=base._parent,
        )

    def evaluate(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        require_approval: Sequence[str] | frozenset[str] | set[str] = (),
    ) -> PermissionEvaluation:
        result = super().evaluate(tool_name, args, require_approval=require_approval)
        if result.effect is PermissionEffect.DENY:
            self._policy_denied.append(tool_name)
        return result

    def clone_for_workspace(self, workspace_dir: pathlib.Path | None) -> _HeadlessPermissionManager:
        cloned = super().clone_for_workspace(workspace_dir)
        return type(self).from_manager(cloned, self._policy_denied)


def _create_headless_approval_gate(denied_tools: list[str], agent_name: str | None = None) -> Any:
    """Recusa chamadas com efeito colateral sem consultar stdin no modo não interativo."""

    def _gate(tool_name: str, args: dict[str, Any]) -> ApprovalDecision:
        del args
        denied_tools.append(tool_name)
        who = f" ({agent_name})" if agent_name else ""
        return ApprovalDecision(
            ApprovalAction.REJECT,
            reason=(
                f"modo headless não interativo{who}: ferramenta '{tool_name}' recusada "
                "sem --auto-approve ou regra de permissão"
            ),
        )

    _gate.for_agent = lambda child_name: _create_headless_approval_gate(  # type: ignore[attr-defined]
        denied_tools,
        agent_name=child_name,
    )
    return _gate


def _build_guardrails_config(
    disabled_guardrails: list[str] | None,
    root_dir: pathlib.Path,
) -> GuardrailsConfig:
    config = GuardrailsConfig.from_env()
    config.root_dir = root_dir.resolve()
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


async def run_headless(
    prompt: str,
    *,
    output_format: str = "text",
    session_id: str | None = None,
    sessions_dir: str | pathlib.Path = DEFAULT_SESSIONS_DIR,
    disabled_guardrails: list[str] | None = None,
    checkpointing: bool = True,
    provider_name: str | None = None,
    model_name: str | None = None,
    provider: Any = None,
    auto_approve: bool = False,
    workspace_dir: str | pathlib.Path | None = None,
    max_turns: int | None = None,
    max_cost: float | None = None,
    approval_mode: str | None = None,
    allow_rules: list[str] | None = None,
    deny_rules: list[str] | None = None,
    ask_rules: list[str] | None = None,
    user_settings_path: str | pathlib.Path | None = None,
    project_settings_path: str | pathlib.Path | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> HeadlessResult:
    """Executa um único prompt em modo headless, persiste a sessão e retorna código de saída."""
    if output_format not in OUTPUT_FORMATS:
        valid = ", ".join(OUTPUT_FORMATS)
        raise ValueError(f"Formato de saída inválido: {output_format!r}. Opções: {valid}.")
    validate_headless_limits(max_turns, max_cost)

    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    active_work_dir = (
        pathlib.Path(workspace_dir).resolve()
        if workspace_dir is not None
        else pathlib.Path.cwd().resolve()
    )

    try:
        if provider is None:
            provider_kwargs: dict[str, Any] = {"model": model_name} if model_name else {}
            active_provider = get_provider(provider_name, **provider_kwargs)
        else:
            active_provider = provider
    except Exception as exc:
        err_msg = f"Erro ao inicializar provedor: {exc}"
        emit_headless_error(
            err_msg,
            output_format=output_format,
            exit_code=EXIT_ERROR,
            stdout=out_stream,
            stderr=err_stream,
        )
        return HeadlessResult(
            exit_code=EXIT_ERROR,
            result="",
            session_id=session_id,
            turns=0,
            cost=0.0,
            tool_calls=[],
            error=err_msg,
        )

    guardrails_config = _build_guardrails_config(disabled_guardrails, active_work_dir)
    discovered_ctx = discover_context(active_work_dir)
    base_instructions = (
        "Você é um assistente de engenharia de software conciso e prestativo. "
        f"Mantenha o contexto das mensagens anteriores.\nWorkspace ativo: {active_work_dir}"
    )
    instructions = f"{base_instructions}\n\n{discovered_ctx}" if discovered_ctx else base_instructions

    cli_mode = approval_mode if approval_mode is not None else ("auto" if auto_approve else None)
    base_pm = load_permissions(
        workspace_dir=active_work_dir,
        cli_mode=cli_mode,
        cli_allow=allow_rules,
        cli_deny=deny_rules,
        cli_ask=ask_rules,
        user_settings_path=user_settings_path,
        project_settings_path=project_settings_path,
    )
    for perm_error in base_pm.errors:
        err_stream.write(f"[Aviso de permissões]: {perm_error}\n")
        err_stream.flush()

    denied_tools: list[str] = []
    policy_denied_tools: list[str] = []
    permission_manager = _HeadlessPermissionManager.from_manager(base_pm, policy_denied_tools)
    effective_auto_approve = permission_manager.mode is ApprovalMode.AUTO

    agent = Agent(
        name="SWE-Agent",
        model=active_provider,
        instructions=instructions,
        guardrails=build_guardrails(guardrails_config),
        tools=build_tools(active_work_dir),
        tool_schemas=list(TOOL_SCHEMAS),
        checkpointing=checkpointing,
        workspace_dir=active_work_dir,
        auto_approve=effective_auto_approve,
        approval_callback=_create_headless_approval_gate(denied_tools),
        permission_manager=permission_manager,
    )

    sessions_path = pathlib.Path(sessions_dir)
    if session_id is not None:
        try:
            validated_id, current_file = resolve_session_target(sessions_path, session_id)
            loaded = agent.load_from_file(current_file)
            session_data = restore_session_data(loaded, fallback_id=validated_id)
        except (FileNotFoundError, ValueError) as exc:
            err_msg = f"Erro ao carregar sessão '{session_id}': {exc}"
            emit_headless_error(
                err_msg,
                output_format=output_format,
                exit_code=EXIT_ERROR,
                session_id=session_id,
                stdout=out_stream,
                stderr=err_stream,
            )
            return HeadlessResult(
                exit_code=EXIT_ERROR,
                result="",
                session_id=session_id,
                turns=0,
                cost=0.0,
                tool_calls=[],
                error=err_msg,
            )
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

    prev_msg_count = len(agent.messages)
    prev_turns = agent.n_turns
    prev_cost = agent.cost
    turn_budget = max_turns if max_turns is not None else agent.max_turns
    cost_budget = float(max_cost) if max_cost is not None else agent.max_cost
    agent.max_turns = prev_turns + turn_budget
    agent.max_cost = prev_cost + cost_budget

    def persist_session() -> pathlib.Path:
        session_data["updated_at"] = datetime.now().isoformat()
        return agent.save_to_file(
            current_file,
            metadata={
                "session_id": session_data["session_id"],
                "started_at": session_data["started_at"],
                "updated_at": session_data["updated_at"],
                "history": session_data["history"],
            },
        )

    session_data["history"].append(
        {
            "speaker": "user",
            "text": prompt,
            "timestamp": datetime.now().isoformat(),
        }
    )

    tool_calls: list[dict[str, Any]] = []
    pending_by_id: dict[str, dict[str, Any]] = {}
    final_text = ""
    persisted_file: pathlib.Path | None = None

    try:
        async with contextlib.aclosing(agent.run_stream(prompt)) as events:
            async for event in events:
                if event.type is EventType.TOOL_START:
                    raw_args = dict(event.tool_args) if event.tool_args is not None else {}
                    sanitized_args = _sanitize_tool_args(
                        raw_args,
                        agent.guardrails,
                        event.tool_name or "",
                    )
                    entry: dict[str, Any] = {
                        "id": event.tool_call_id,
                        "name": event.tool_name,
                        "args": sanitized_args,
                        "output": None,
                        "agent_name": event.agent_name,
                    }
                    tool_calls.append(entry)
                    if event.tool_call_id:
                        pending_by_id[event.tool_call_id] = entry
                elif event.type is EventType.TOOL_END:
                    matched = pending_by_id.pop(event.tool_call_id, None) if event.tool_call_id else None
                    if matched is None:
                        for candidate in reversed(tool_calls):
                            if candidate["name"] == event.tool_name and candidate["output"] is None:
                                matched = candidate
                                break
                    if matched is not None:
                        matched["output"] = event.tool_output
                elif event.type is EventType.FINAL:
                    final_text = event.text

                if output_format == "stream-json":
                    ev_turns = agent.n_turns - prev_turns if event.type is EventType.FINAL else None
                    ev_cost = max(0.0, agent.cost - prev_cost) if event.type is EventType.FINAL else None
                    payload = serialize_agent_event(
                        event,
                        session_id=session_data["session_id"],
                        turns=ev_turns,
                        cost=ev_cost,
                        guardrails=agent.guardrails,
                    )
                    out_stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
                    out_stream.flush()
    except (AgentLimitError, StopIteration) as exc:
        run_turns = agent.n_turns - prev_turns
        run_cost = max(0.0, agent.cost - prev_cost)
        persisted_file = persist_session()
        err_msg = f"Limite atingido: {exc}"
        emit_headless_error(
            err_msg,
            output_format=output_format,
            exit_code=EXIT_LIMIT_REACHED,
            session_id=session_data["session_id"],
            turns=run_turns,
            cost=run_cost,
            tool_calls=tool_calls,
            stdout=out_stream,
            stderr=err_stream,
        )
        return HeadlessResult(
            exit_code=EXIT_LIMIT_REACHED,
            result="",
            session_id=session_data["session_id"],
            turns=run_turns,
            cost=run_cost,
            tool_calls=tool_calls,
            error=err_msg,
            persisted_file=persisted_file,
        )
    except Exception as exc:
        run_turns = agent.n_turns - prev_turns
        run_cost = max(0.0, agent.cost - prev_cost)
        if agent.n_turns == prev_turns:
            del agent.messages[prev_msg_count:]
            session_data["history"].pop()
        else:
            persisted_file = persist_session()
        err_msg = f"{type(exc).__name__}: {exc}"
        if agent.last_rollback_message:
            err_msg = f"{err_msg} (Rollback automático: {agent.last_rollback_message})"
        emit_headless_error(
            err_msg,
            output_format=output_format,
            exit_code=EXIT_ERROR,
            session_id=session_data["session_id"],
            turns=run_turns,
            cost=run_cost,
            tool_calls=tool_calls,
            stdout=out_stream,
            stderr=err_stream,
        )
        return HeadlessResult(
            exit_code=EXIT_ERROR,
            result="",
            session_id=session_data["session_id"],
            turns=run_turns,
            cost=run_cost,
            tool_calls=tool_calls,
            error=err_msg,
            persisted_file=persisted_file,
        )

    run_turns = agent.n_turns - prev_turns
    run_cost = max(0.0, agent.cost - prev_cost)
    session_data["history"].append(
        {
            "speaker": "agent",
            "text": final_text,
            "timestamp": datetime.now().isoformat(),
        }
    )
    persisted_file = persist_session()

    all_denied = list(dict.fromkeys([*policy_denied_tools, *denied_tools]))
    if all_denied:
        unique_denied = ", ".join(all_denied)
        if denied_tools and policy_denied_tools:
            err_msg = f"Ação recusada por falta de aprovação ou política de permissão: {unique_denied}"
        elif policy_denied_tools:
            err_msg = f"Ação recusada por política de permissão: {unique_denied}"
        else:
            err_msg = f"Ação recusada por falta de aprovação: {unique_denied}"
        exit_code = EXIT_APPROVAL_DENIED
    else:
        err_msg = None
        exit_code = EXIT_SUCCESS

    result = HeadlessResult(
        exit_code=exit_code,
        result=final_text,
        session_id=session_data["session_id"],
        turns=run_turns,
        cost=run_cost,
        tool_calls=tool_calls,
        error=err_msg,
        persisted_file=persisted_file,
    )

    if output_format == "text":
        if final_text:
            out_stream.write(final_text if final_text.endswith("\n") else final_text + "\n")
            out_stream.flush()
        if err_msg is not None:
            err_stream.write(f"[Aprovação recusada]: {err_msg}\n")
            err_stream.flush()
    elif output_format == "json":
        out_stream.write(json.dumps(result.to_json_dict(), ensure_ascii=False, default=str) + "\n")
        out_stream.flush()
    elif output_format == "stream-json" and err_msg is not None:
        emit_headless_error(
            err_msg,
            output_format="stream-json",
            exit_code=exit_code,
            session_id=session_data["session_id"],
            turns=run_turns,
            cost=run_cost,
            stdout=out_stream,
            stderr=err_stream,
        )

    return result


__all__ = [
    "EXIT_APPROVAL_DENIED",
    "EXIT_ERROR",
    "EXIT_LIMIT_REACHED",
    "EXIT_SUCCESS",
    "HeadlessResult",
    "OUTPUT_FORMATS",
    "emit_headless_error",
    "resolve_headless_prompt",
    "run_headless",
    "serialize_agent_event",
    "validate_headless_limits",
]
