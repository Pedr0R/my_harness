"""Configuração e montagem compartilhada de runtime para os modos interativo e headless."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import pathlib
from typing import Any

from agent import Agent, ApprovalCallback, discover_context
from guardrails import GuardrailsConfig, build_guardrails
from permissions import ApprovalMode, PermissionManager, load_permissions
from providers import get_provider
from tools import TOOL_SCHEMAS, build_tools


class ProviderInitError(RuntimeError):
    """Erro levantado quando a inicialização do provedor de modelo falha."""


@dataclass(frozen=True)
class RuntimeOptions:
    """Opções compartilhadas de inicialização do agente entre CLI interativa e headless."""

    workspace_dir: str | pathlib.Path | None = None
    provider_name: str | None = None
    model_name: str | None = None
    provider: Any = None
    disabled_guardrails: Sequence[str] | None = None
    checkpointing: bool = True
    auto_approve: bool = False
    approval_mode: str | None = None
    allow_rules: Sequence[str] | None = None
    deny_rules: Sequence[str] | None = None
    ask_rules: Sequence[str] | None = None
    user_settings_path: str | pathlib.Path | None = None
    project_settings_path: str | pathlib.Path | None = None
    session_id: str | None = None
    sessions_dir: str | pathlib.Path | None = None
    max_turns: int | None = None
    max_cost: float | None = None


@dataclass(frozen=True)
class AssembledRuntime:
    """Resultado consolidado da montagem de dependências para uma execução do agente."""

    workspace_dir: pathlib.Path
    provider: Any
    guardrails_config: GuardrailsConfig
    permission_manager: PermissionManager
    permission_errors: list[str]
    instructions: str
    agent: Agent


def validate_run_limits(max_turns: int | None, max_cost: float | None) -> None:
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


def resolve_workspace_dir(workspace_dir: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve o diretório raiz ativo do workspace."""
    if workspace_dir is not None:
        return pathlib.Path(workspace_dir).resolve()
    return pathlib.Path.cwd().resolve()


def build_cli_instructions(workspace_dir: pathlib.Path) -> str:
    """Constrói as instruções de sistema com contexto descoberto do workspace."""
    discovered_ctx = discover_context(workspace_dir)
    base_instructions = (
        "Você é um assistente de engenharia de software conciso e prestativo. "
        f"Mantenha o contexto das mensagens anteriores.\nWorkspace ativo: {workspace_dir}"
    )
    return f"{base_instructions}\n\n{discovered_ctx}" if discovered_ctx else base_instructions


def apply_relative_budgets(
    agent: Agent,
    *,
    max_turns: int | None,
    max_cost: float | None,
    default_turns: int | None = None,
    default_cost: float | None = None,
) -> None:
    """Aplica orçamentos de turnos e custo de forma relativa ao estado atual do agente."""
    turn_budget = (
        max_turns
        if max_turns is not None
        else (default_turns if default_turns is not None else agent.max_turns)
    )
    cost_budget = (
        float(max_cost)
        if max_cost is not None
        else float(default_cost if default_cost is not None else agent.max_cost)
    )
    agent.max_turns = agent.n_turns + turn_budget
    agent.max_cost = agent.cost + cost_budget


def bootstrap_runtime(
    options: RuntimeOptions,
    *,
    agent_name: str = "SWE-Agent",
    approval_callback_factory: Callable[[PermissionManager], ApprovalCallback | None] | None = None,
    wrap_permission_manager: Callable[[PermissionManager], PermissionManager] | None = None,
    provider_factory: Callable[..., Any] | None = None,
    agent_cls: Callable[..., Agent] | None = None,
) -> AssembledRuntime:
    """Monta workspace, provedor, guardrails, permissões, instruções e agente em um único caminho."""
    validate_run_limits(options.max_turns, options.max_cost)
    active_work_dir = resolve_workspace_dir(options.workspace_dir)
    guardrails_config = GuardrailsConfig.from_env_with_disabled(
        options.disabled_guardrails,
        root_dir=active_work_dir,
    )

    if options.provider is not None:
        active_provider = options.provider
    else:
        factory = provider_factory if provider_factory is not None else get_provider
        provider_kwargs: dict[str, Any] = {"model": options.model_name} if options.model_name else {}
        try:
            active_provider = factory(options.provider_name, **provider_kwargs)
        except Exception as exc:
            raise ProviderInitError(str(exc)) from exc

    instructions = build_cli_instructions(active_work_dir)
    cli_mode = (
        options.approval_mode
        if options.approval_mode is not None
        else ("auto" if options.auto_approve else None)
    )
    base_pm = load_permissions(
        workspace_dir=active_work_dir,
        cli_mode=cli_mode,
        cli_allow=list(options.allow_rules) if options.allow_rules is not None else None,
        cli_deny=list(options.deny_rules) if options.deny_rules is not None else None,
        cli_ask=list(options.ask_rules) if options.ask_rules is not None else None,
        user_settings_path=options.user_settings_path,
        project_settings_path=options.project_settings_path,
    )
    permission_errors = list(base_pm.errors)
    permission_manager = (
        wrap_permission_manager(base_pm) if wrap_permission_manager is not None else base_pm
    )
    effective_auto_approve = permission_manager.mode is ApprovalMode.AUTO
    approval_callback = (
        approval_callback_factory(permission_manager)
        if approval_callback_factory is not None
        else None
    )

    agent_kwargs: dict[str, Any] = {}
    if options.max_turns is not None:
        agent_kwargs["max_turns"] = options.max_turns
    if options.max_cost is not None:
        agent_kwargs["max_cost"] = options.max_cost

    target_agent_cls = agent_cls if agent_cls is not None else Agent
    agent = target_agent_cls(
        name=agent_name,
        model=active_provider,
        instructions=instructions,
        guardrails=build_guardrails(guardrails_config),
        tools=build_tools(active_work_dir),
        tool_schemas=list(TOOL_SCHEMAS),
        checkpointing=options.checkpointing,
        workspace_dir=active_work_dir,
        auto_approve=effective_auto_approve,
        approval_callback=approval_callback,
        permission_manager=permission_manager,
        **agent_kwargs,
    )

    return AssembledRuntime(
        workspace_dir=active_work_dir,
        provider=active_provider,
        guardrails_config=guardrails_config,
        permission_manager=permission_manager,
        permission_errors=permission_errors,
        instructions=instructions,
        agent=agent,
    )


__all__ = [
    "AssembledRuntime",
    "ProviderInitError",
    "RuntimeOptions",
    "apply_relative_budgets",
    "bootstrap_runtime",
    "build_cli_instructions",
    "resolve_workspace_dir",
    "validate_run_limits",
]
