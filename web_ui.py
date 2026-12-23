"""Backend FastAPI e controlador de runtime para a interface web do my_harness."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
import contextlib
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import difflib
from enum import Enum
import importlib.metadata
import json
import os
import pathlib
import re
import sys
import tempfile
import threading
import time
from typing import Any, Literal
import uuid
import webbrowser

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agent import Agent, AgentLimitError, ApprovalAction, ApprovalDecision, EventType
from guardrails import GUARDRAIL_CHOICES, GUARDRAIL_NAMES
from permissions import APPROVAL_MODES, ApprovalMode, PermissionManager, suggest_permission_rule
from providers import get_provider
from providers.env import load_runtime_env
from runtime import (
    AssembledRuntime,
    ProviderInitError,
    RuntimeOptions,
    apply_relative_budgets,
    bootstrap_runtime,
    validate_run_limits,
)
from session import (
    generate_session_id,
    list_saved_sessions,
    resolve_default_sessions_dir,
    resolve_session_path,
    resolve_session_target,
    restore_session_data,
)
from tools.common import IGNORED_DIRS
from workspace import _find_git_repo, is_sensitive_path


WEB_THEME_NAMES: tuple[str, ...] = ("dark", "light", "colorblind")
DEFAULT_WEB_THEME: str = "dark"
AVAILABLE_PROVIDERS: tuple[str, ...] = ("gemini", "grok", "openai", "deepseek", "ollama")

_VALID_APPROVAL_ACTIONS: frozenset[str] = frozenset({"approve", "reject", "approve_all"})
_FAILED_OUTPUT_PREFIXES: tuple[str, ...] = ("ERRO", "Blocked", "Ação recusada")


class RuntimeBusyError(RuntimeError):
    """Erro levantado quando uma operação exige o controlador ocioso."""


class ApprovalNotFoundError(LookupError):
    """Erro levantado quando o ID de aprovação não corresponde a uma pendência ativa."""


class RunPhase(str, Enum):
    """Estado explícito do ciclo de execução do controlador web."""

    IDLE = "idle"
    STREAMING = "streaming"
    AWAITING_APPROVAL = "awaiting_approval"


@dataclass(frozen=True)
class ToolPreview:
    """Visualização estruturada dos argumentos de uma chamada de ferramenta."""

    kind: Literal["command", "diff", "json"]
    text: str


@dataclass(frozen=True)
class PendingApproval:
    """Solicitação de aprovação humana (HitL) aguardando decisão do cliente web."""

    approval_id: str
    tool_name: str
    tool_args: dict[str, Any]
    preview_kind: Literal["command", "diff", "json"]
    preview_text: str
    suggested_rule: str | None
    created_at: str
    agent_name: str | None = None


def default_web_config_path(home_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Resolve o caminho padrão de configuração compartilhado (~/.myhns/config.json)."""
    if home_dir is not None:
        base = pathlib.Path(home_dir).expanduser().resolve()
    else:
        try:
            base = pathlib.Path.home().resolve()
        except RuntimeError:
            base = pathlib.Path(tempfile.gettempdir()).resolve()
    return base / ".myhns" / "config.json"


def load_web_theme_preference(config_path: pathlib.Path | None = None) -> str | None:
    """Lê a preferência de tema web salva; retorna None se ausente ou incompatível."""
    path = pathlib.Path(config_path) if config_path is not None else default_web_config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("theme")
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in WEB_THEME_NAMES else None


def save_web_theme_preference(name: str, config_path: pathlib.Path | None = None) -> bool:
    """Persiste atomicamente o tema em config.json preservando demais chaves."""
    if not isinstance(name, str):
        return False
    normalized = name.strip().lower()
    if normalized not in WEB_THEME_NAMES:
        return False

    path = pathlib.Path(config_path) if config_path is not None else default_web_config_path()
    data: dict[str, Any] = {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, ValueError):
        pass

    data["theme"] = normalized
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=str(path.parent))
        tmp_path = pathlib.Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_path, path)
        except Exception:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
    except OSError:
        return False
    return True


def _normalize_display_path(raw_path: Any) -> str:
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/") or "file"


def build_tool_preview(
    tool_name: str,
    tool_args: Mapping[str, Any],
    workspace_dir: pathlib.Path | None = None,
) -> ToolPreview:
    """Constrói uma prévia segura (comando, diff unificado ou JSON) para uma ferramenta."""
    if tool_name == "bash":
        return ToolPreview(kind="command", text=str(tool_args.get("cmd", "")))

    if tool_name == "apply_patch":
        return ToolPreview(kind="diff", text=str(tool_args.get("patch", "")))

    if tool_name == "search_replace":
        display_path = _normalize_display_path(tool_args.get("path"))
        old_lines = str(tool_args.get("old_string", "")).splitlines()
        new_lines = str(tool_args.get("new_string", "")).splitlines()
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{display_path}",
                tofile=f"b/{display_path}",
                lineterm="",
            )
        )
        return ToolPreview(kind="diff", text="\n".join(diff_lines))

    if tool_name == "write_file":
        raw_path = str(tool_args.get("path", "") or "")
        display_path = _normalize_display_path(raw_path)
        new_lines = str(tool_args.get("content", "")).splitlines()
        old_lines: list[str] = []
        has_existing = False

        if workspace_dir is not None and raw_path.strip():
            try:
                ws_resolved = pathlib.Path(workspace_dir).resolve()
                candidate = pathlib.Path(raw_path)
                resolved = candidate.resolve() if candidate.is_absolute() else (ws_resolved / candidate).resolve()
                if is_sensitive_path(resolved, ws_resolved) is None and resolved.is_file():
                    old_lines = resolved.read_text(encoding="utf-8").splitlines()
                    has_existing = True
            except (OSError, UnicodeDecodeError, ValueError):
                old_lines = []
                has_existing = False

        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{display_path}" if has_existing else "/dev/null",
                tofile=f"b/{display_path}",
                lineterm="",
            )
        )
        return ToolPreview(kind="diff", text="\n".join(diff_lines))

    return ToolPreview(
        kind="json",
        text=json.dumps(dict(tool_args), indent=2, ensure_ascii=False, default=str),
    )


def _read_git_branch(workspace_dir: pathlib.Path) -> str | None:
    repo_info = _find_git_repo(workspace_dir)
    if repo_info is None:
        return None
    _, git_dir = repo_info
    head_path = git_dir / "HEAD"
    try:
        raw = head_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if raw.startswith("ref: "):
        ref = raw[5:].strip()
        if ref.startswith("refs/heads/"):
            return ref[len("refs/heads/") :]
        return ref
    return raw[:8] if raw else None


def build_workspace_tree(
    workspace_dir: pathlib.Path,
    *,
    max_depth: int = 3,
    max_entries: int = 120,
) -> list[dict[str, Any]]:
    """Constrói uma árvore segura de arquivos do workspace respeitando sandbox e IGNORED_DIRS."""
    root = pathlib.Path(workspace_dir).resolve()
    if not root.is_dir():
        return []

    remaining = max_entries

    def _walk(directory: pathlib.Path, depth: int) -> list[dict[str, Any]]:
        nonlocal remaining
        if depth > max_depth or remaining <= 0:
            return []
        try:
            raw_children = list(directory.iterdir())
        except OSError:
            return []

        raw_children.sort(key=lambda item: (not item.is_dir(), item.name.lower()))
        nodes: list[dict[str, Any]] = []
        for child in raw_children:
            if remaining <= 0:
                break
            if child.name in IGNORED_DIRS or child.name == ".git":
                continue
            try:
                resolved = child.resolve()
            except OSError:
                continue
            if is_sensitive_path(resolved, root) is not None:
                continue
            rel_path = resolved.relative_to(root).as_posix()
            remaining -= 1
            if child.is_dir():
                nodes.append(
                    {
                        "name": child.name,
                        "path": rel_path,
                        "kind": "dir",
                        "children": _walk(child, depth + 1) if depth < max_depth else [],
                    }
                )
            else:
                nodes.append(
                    {
                        "name": child.name,
                        "path": rel_path,
                        "kind": "file",
                        "children": [],
                    }
                )
        return nodes

    return _walk(root, 1)


def _get_package_version() -> str:
    try:
        return importlib.metadata.version("my-harness")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


def _format_provider_label(provider: Any) -> str:
    model_name = getattr(provider, "model_name", getattr(provider, "model", None))
    cls_name = type(provider).__name__
    return f"{cls_name} ({model_name})" if model_name else cls_name


def _infer_provider_name(provider: Any, requested_name: str | None = None) -> str:
    if requested_name and requested_name.strip():
        cleaned = requested_name.strip().lower()
        for canonical in AVAILABLE_PROVIDERS:
            if cleaned == canonical or cleaned.startswith(canonical):
                return canonical
        return cleaned

    cls_name = type(provider).__name__.lower()
    if "gemini" in cls_name:
        return "gemini"
    if "replay" in cls_name:
        return "replay"
    if "fallback" in cls_name:
        return "fallback"

    base_url = str(getattr(provider, "base_url", "") or "").lower()
    if "x.ai" in base_url:
        return "grok"
    if "openai.com" in base_url:
        return "openai"
    if "deepseek.com" in base_url:
        return "deepseek"
    if "11434" in base_url or str(getattr(provider, "api_key", "") or "") == "ollama":
        return "ollama"

    env_default = os.getenv("DEFAULT_PROVIDER", "").strip().lower()
    if env_default:
        for canonical in AVAILABLE_PROVIDERS:
            if env_default == canonical or env_default.startswith(canonical):
                return canonical
        return env_default
    return cls_name


def _is_tool_output_failed(tool_output: str) -> bool:
    return tool_output.lstrip().startswith(_FAILED_OUTPUT_PREFIXES)


def _format_web_error(exc: Exception) -> str:
    text = str(exc)
    retry_match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?s)", text, flags=re.IGNORECASE)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        hint = (
            f" Aguarde ~{retry_match.group(1)} e tente novamente."
            if retry_match
            else " Aguarde alguns segundos e tente novamente."
        )
        return f"Limite de requisições da API (429): cota temporariamente excedida.{hint}"
    first_line = text.splitlines()[0].strip() if text else type(exc).__name__
    return f"{type(exc).__name__}: {first_line}"


def _build_session_data(
    session_id: str,
    *,
    started_at: str | None = None,
    updated_at: str | None = None,
    ended_at: str | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now_iso = datetime.now().isoformat()
    entries = list(history) if history is not None else []
    return {
        "session_id": session_id,
        "started_at": started_at or now_iso,
        "updated_at": updated_at or now_iso,
        "ended_at": ended_at,
        "total_interactions": len(entries) // 2,
        "history": entries,
    }


class _WebApprovalCallback:
    def __init__(self, controller: WebRuntimeController, agent_name: str | None = None) -> None:
        self._controller = controller
        self._agent_name = agent_name

    async def __call__(self, tool_name: str, tool_args: dict[str, Any]) -> ApprovalDecision:
        return await self._controller._handle_approval_request(
            tool_name,
            tool_args,
            agent_name=self._agent_name,
        )

    def for_agent(
        self,
        child_name: str,
        permission_manager: PermissionManager | None = None,
    ) -> _WebApprovalCallback:
        del permission_manager
        return _WebApprovalCallback(self._controller, agent_name=child_name)


class WebRuntimeController:
    """Controlador stateful que liga Agent/runtime à API HTTP/SSE da Web UI."""

    def __init__(
        self,
        options: RuntimeOptions,
        theme: str | None = None,
        config_path: pathlib.Path | None = None,
        provider_factory: Callable[..., Any] | None = None,
        agent_cls: Callable[..., Agent] | None = None,
    ) -> None:
        self.options = options
        self.config_path = pathlib.Path(config_path) if config_path is not None else default_web_config_path()
        self._provider_factory = provider_factory

        if theme is not None and theme.strip():
            normalized_theme = theme.strip().lower()
            if normalized_theme not in WEB_THEME_NAMES:
                raise ValueError(
                    f"Tema inválido: {theme!r}. Opções válidas: {', '.join(WEB_THEME_NAMES)}."
                )
            self.theme = normalized_theme
        else:
            self.theme = load_web_theme_preference(self.config_path) or DEFAULT_WEB_THEME

        self.phase: RunPhase = RunPhase.IDLE
        self._approval_lock = asyncio.Lock()
        self._active_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] | None = None
        self._pending_approval: PendingApproval | None = None
        self._pending_future: asyncio.Future[ApprovalDecision] | None = None

        self._runtime: AssembledRuntime = bootstrap_runtime(
            options,
            agent_name="SWE-Agent",
            approval_callback_factory=self._build_approval_callback,
            provider_factory=provider_factory,
            agent_cls=agent_cls,
        )
        self.workspace_dir: pathlib.Path = self._runtime.workspace_dir
        self.agent: Agent = self._runtime.agent
        self.guardrails_config = self._runtime.guardrails_config
        self.permission_manager: PermissionManager = self._runtime.permission_manager
        self.permission_errors: list[str] = list(self._runtime.permission_errors)
        self._default_turns: int = self.agent.max_turns
        self._default_cost: float = self.agent.max_cost
        self.provider_name: str = _infer_provider_name(self.agent.model, options.provider_name)

        self._agent_cls = agent_cls
        self._uses_default_sessions_dir = options.sessions_dir is None
        self.sessions_dir: pathlib.Path = (
            pathlib.Path(options.sessions_dir).expanduser().resolve()
            if options.sessions_dir is not None
            else resolve_default_sessions_dir(self.workspace_dir)
        )

        if options.session_id is not None:
            validated_id, target_file = resolve_session_target(self.sessions_dir, options.session_id)
            loaded = self.agent.load_from_file(target_file)
            restored = restore_session_data(loaded, fallback_id=validated_id)
            self.session_data: dict[str, Any] = _build_session_data(
                restored["session_id"],
                started_at=restored["started_at"],
                updated_at=restored["updated_at"],
                ended_at=loaded.get("ended_at"),
                history=restored["history"],
            )
            self.session_path: pathlib.Path = target_file
        else:
            new_id = generate_session_id(self.sessions_dir)
            _, target_file = resolve_session_path(self.sessions_dir, new_id)
            self.session_data = _build_session_data(new_id)
            self.session_path = target_file

        apply_relative_budgets(
            self.agent,
            max_turns=self.options.max_turns,
            max_cost=self.options.max_cost,
            default_turns=self._default_turns,
            default_cost=self._default_cost,
        )

    @property
    def session_id(self) -> str:
        return str(self.session_data["session_id"])

    @property
    def model_name(self) -> str:
        return str(getattr(self.agent.model, "model_name", getattr(self.agent.model, "model", "")) or "")

    @property
    def checkpoint_status(self) -> str:
        if not self.options.checkpointing:
            return "desabilitado"
        if _find_git_repo(self.workspace_dir) is not None:
            return "ativo"
        return "indisponível"

    def _build_approval_callback(self, _permission_manager: PermissionManager) -> _WebApprovalCallback:
        return _WebApprovalCallback(self)

    def _ensure_idle(self) -> None:
        if self.phase is not RunPhase.IDLE:
            raise RuntimeBusyError(
                f"Operação indisponível enquanto o agente está em estado '{self.phase.value}'."
            )

    def _persist_session(self) -> pathlib.Path:
        now_iso = datetime.now().isoformat()
        self.session_data["updated_at"] = now_iso
        self.session_data["total_interactions"] = len(self.session_data["history"]) // 2
        return self.agent.save_to_file(
            self.session_path,
            metadata={
                "session_id": self.session_data["session_id"],
                "started_at": self.session_data["started_at"],
                "updated_at": self.session_data["updated_at"],
                "ended_at": self.session_data.get("ended_at"),
                "total_interactions": self.session_data["total_interactions"],
                "history": self.session_data["history"],
            },
        )

    async def _handle_approval_request(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        agent_name: str | None = None,
    ) -> ApprovalDecision:
        async with self._approval_lock:
            queue = self._active_queue
            if queue is None:
                return ApprovalDecision(ApprovalAction.REJECT, reason="nenhum cliente web conectado")

            args_copy = dict(tool_args)
            preview = build_tool_preview(tool_name, args_copy, self.workspace_dir)
            suggested_rule = suggest_permission_rule(
                tool_name,
                args_copy,
                workspace_dir=self.workspace_dir,
            )
            pending = PendingApproval(
                approval_id=uuid.uuid4().hex[:12],
                tool_name=tool_name,
                tool_args=args_copy,
                preview_kind=preview.kind,
                preview_text=preview.text,
                suggested_rule=suggested_rule,
                created_at=datetime.now().isoformat(),
                agent_name=agent_name,
            )
            loop = asyncio.get_running_loop()
            future: asyncio.Future[ApprovalDecision] = loop.create_future()
            self._pending_approval = pending
            self._pending_future = future
            self.phase = RunPhase.AWAITING_APPROVAL
            await queue.put(("approval_required", asdict(pending)))

            try:
                decision = await future
            finally:
                self._pending_approval = None
                self._pending_future = None
                if self._active_queue is queue:
                    self.phase = RunPhase.STREAMING

            await queue.put(
                (
                    "approval_resolved",
                    {
                        "approval_id": pending.approval_id,
                        "action": decision.action.value,
                        "reason": decision.reason,
                    },
                )
            )
            return decision

    def list_sessions(self) -> list[dict[str, Any]]:
        return list_saved_sessions(self.sessions_dir)

    def snapshot(self) -> dict[str, Any]:
        guardrail_details = {
            name: bool(getattr(self.guardrails_config, name, False)) for name in GUARDRAIL_NAMES
        }
        active_guardrails = sum(1 for enabled in guardrail_details.values() if enabled)
        history = [dict(entry) for entry in self.session_data["history"]]
        registered_tools = sorted(self.agent.tools.keys()) if isinstance(self.agent.tools, Mapping) else []
        return {
            "version": _get_package_version(),
            "phase": self.phase.value,
            "theme": self.theme,
            "workspace": str(self.workspace_dir),
            "provider": {
                "name": self.provider_name,
                "model": self.model_name,
                "label": _format_provider_label(self.agent.model),
                "available_providers": list(AVAILABLE_PROVIDERS),
            },
            "checkpoint": {
                "status": self.checkpoint_status,
                "available_undos": len(getattr(self.agent, "_checkpoints", [])),
                "git_branch": _read_git_branch(self.workspace_dir),
            },
            "guardrails": {
                "active": active_guardrails,
                "total": len(GUARDRAIL_NAMES),
                "details": guardrail_details,
            },
            "permissions": {
                "mode": self.permission_manager.mode.value,
                "auto_approve": bool(self.agent.auto_approve),
                "errors": list(self.permission_errors),
            },
            "metrics": {
                "interactions": len(history) // 2,
                "n_turns": int(self.agent.n_turns),
                "max_turns": int(self.agent.max_turns),
                "cost": float(self.agent.cost),
                "max_cost": float(self.agent.max_cost),
            },
            "tools": registered_tools,
            "session": {
                "session_id": self.session_id,
                "sessions_dir": str(self.sessions_dir),
                "history": history,
            },
            "pending_approval": asdict(self._pending_approval) if self._pending_approval is not None else None,
            "sessions": self.list_sessions(),
        }

    def new_session(self) -> dict[str, Any]:
        self._ensure_idle()
        self.agent.reset_session()
        self.agent.cost = 0.0
        new_id = generate_session_id(self.sessions_dir)
        _, target_file = resolve_session_path(self.sessions_dir, new_id)
        self.session_data = _build_session_data(new_id)
        self.session_path = target_file
        apply_relative_budgets(
            self.agent,
            max_turns=self.options.max_turns,
            max_cost=self.options.max_cost,
            default_turns=self._default_turns,
            default_cost=self._default_cost,
        )
        return self.snapshot()

    def select_session(self, session_id: str) -> dict[str, Any]:
        self._ensure_idle()
        validated_id, target_file = resolve_session_path(self.sessions_dir, session_id)
        loaded = self.agent.load_from_file(target_file)
        restored = restore_session_data(loaded, fallback_id=validated_id)
        self.session_data = _build_session_data(
            restored["session_id"],
            started_at=restored["started_at"],
            updated_at=restored["updated_at"],
            ended_at=loaded.get("ended_at"),
            history=restored["history"],
        )
        self.session_path = target_file
        apply_relative_budgets(
            self.agent,
            max_turns=self.options.max_turns,
            max_cost=self.options.max_cost,
            default_turns=self._default_turns,
            default_cost=self._default_cost,
        )
        return self.snapshot()

    def set_theme(self, theme: str) -> tuple[str, bool]:
        normalized = theme.strip().lower() if isinstance(theme, str) else ""
        if normalized not in WEB_THEME_NAMES:
            raise ValueError(
                f"Tema inválido: {theme!r}. Opções válidas: {', '.join(WEB_THEME_NAMES)}."
            )
        self.theme = normalized
        persisted = save_web_theme_preference(normalized, self.config_path)
        return normalized, persisted

    def set_auto_approve(self, enabled: bool) -> dict[str, Any]:
        flag = bool(enabled)
        self.agent.auto_approve = flag
        self.permission_manager.set_mode(
            ApprovalMode.AUTO if flag else ApprovalMode.DEFAULT,
            source="session",
        )
        return self.snapshot()

    def switch_provider(self, provider_name: str, model_name: str | None = None) -> dict[str, Any]:
        self._ensure_idle()
        cleaned = provider_name.strip().lower() if isinstance(provider_name, str) else ""
        if not cleaned:
            raise ValueError("Nome do provedor não pode ser vazio.")
        factory = self._provider_factory if self._provider_factory is not None else get_provider
        provider_kwargs: dict[str, Any] = {}
        if model_name is not None and model_name.strip():
            provider_kwargs["model"] = model_name.strip()
        new_provider = factory(cleaned, **provider_kwargs)
        self.agent.model = new_provider
        self.provider_name = _infer_provider_name(new_provider, cleaned)
        return self.snapshot()

    def switch_workspace(self, workspace_dir: str) -> dict[str, Any]:
        self._ensure_idle()
        cleaned = workspace_dir.strip() if isinstance(workspace_dir, str) else ""
        if not cleaned:
            raise ValueError("Caminho do workspace não pode ser vazio.")
        target = pathlib.Path(cleaned).expanduser().resolve()
        if not target.exists() or not target.is_dir():
            raise ValueError(f"Diretório de workspace inválido: {workspace_dir!r}.")

        next_options = replace(
            self.options,
            workspace_dir=target,
            provider=self.agent.model,
            provider_name=self.provider_name,
            model_name=self.model_name or None,
            session_id=None,
            sessions_dir=None if self._uses_default_sessions_dir else self.options.sessions_dir,
            auto_approve=bool(self.agent.auto_approve),
            approval_mode=self.permission_manager.mode.value,
        )
        next_runtime = bootstrap_runtime(
            next_options,
            agent_name="SWE-Agent",
            approval_callback_factory=self._build_approval_callback,
            provider_factory=self._provider_factory,
            agent_cls=self._agent_cls,
        )
        next_sessions_dir = (
            pathlib.Path(next_options.sessions_dir).expanduser().resolve()
            if next_options.sessions_dir is not None
            else resolve_default_sessions_dir(next_runtime.workspace_dir)
        )
        new_id = generate_session_id(next_sessions_dir)
        _, target_file = resolve_session_path(next_sessions_dir, new_id)

        self.options = next_options
        self._runtime = next_runtime
        self.workspace_dir = next_runtime.workspace_dir
        self.agent = next_runtime.agent
        self.guardrails_config = next_runtime.guardrails_config
        self.permission_manager = next_runtime.permission_manager
        self.permission_errors = list(next_runtime.permission_errors)
        self.sessions_dir = next_sessions_dir
        self.session_data = _build_session_data(new_id)
        self.session_path = target_file
        apply_relative_budgets(
            self.agent,
            max_turns=self.options.max_turns,
            max_cost=self.options.max_cost,
            default_turns=self._default_turns,
            default_cost=self._default_cost,
        )
        return self.snapshot()

    def undo_last_turn(self) -> dict[str, Any]:
        self._ensure_idle()
        result = self.agent.undo_last_turn()
        return {
            "ok": result.ok,
            "message": result.message,
            "restored_files": result.restored_files,
            "removed_files": result.removed_files,
            "state": self.snapshot(),
        }

    def resolve_approval(
        self,
        approval_id: str,
        action: str,
        reason: str | None = None,
    ) -> ApprovalDecision:
        normalized_action = action.strip().lower() if isinstance(action, str) else ""
        if normalized_action not in _VALID_APPROVAL_ACTIONS:
            raise ValueError(
                f"Ação de aprovação inválida: {action!r}. Use 'approve', 'reject' ou 'approve_all'."
            )

        if (
            self._pending_approval is None
            or self._pending_future is None
            or self._pending_approval.approval_id != approval_id
            or self._pending_future.done()
        ):
            raise ApprovalNotFoundError(f"Nenhuma aprovação pendente encontrada para '{approval_id}'.")

        cleaned_reason = reason.strip() if isinstance(reason, str) and reason.strip() else None
        decision = ApprovalDecision(action=ApprovalAction(normalized_action), reason=cleaned_reason)
        self._pending_future.set_result(decision)
        return decision

    def stream_message(self, message: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        cleaned = message.strip() if isinstance(message, str) else ""
        if not cleaned:
            raise ValueError("A mensagem não pode ser vazia.")
        self._ensure_idle()
        return self._run_stream_iterator(cleaned)

    async def _run_stream_iterator(self, message: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        self._ensure_idle()
        self.phase = RunPhase.STREAMING
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        self._active_queue = queue

        prev_msg_count = len(self.agent.messages)
        prev_turns = self.agent.n_turns
        self.session_data["history"].append(
            {
                "speaker": "user",
                "text": message,
                "timestamp": datetime.now().isoformat(),
            }
        )

        collected_tools: list[dict[str, Any]] = []
        tools_by_id: dict[str, dict[str, Any]] = {}
        tool_started_at: dict[str, float] = {}
        final_text = ""
        final_agent_name = self.agent.name
        had_final = False

        async def _produce() -> None:
            nonlocal final_text, final_agent_name, had_final
            try:
                async with contextlib.aclosing(self.agent.run_stream(message)) as events:
                    async for event in events:
                        if event.agent_name:
                            final_agent_name = event.agent_name
                        if event.type is EventType.TOKEN:
                            if event.text:
                                await queue.put(
                                    (
                                        "token",
                                        {
                                            "text": event.text,
                                            "agent_name": event.agent_name or self.agent.name,
                                        },
                                    )
                                )
                        elif event.type is EventType.TOOL_START:
                            tool_name = event.tool_name or "ferramenta"
                            tool_args = dict(event.tool_args) if isinstance(event.tool_args, dict) else {}
                            call_id = event.tool_call_id or f"call_{uuid.uuid4().hex[:8]}"
                            preview = build_tool_preview(tool_name, tool_args, self.workspace_dir)
                            tool_record: dict[str, Any] = {
                                "tool_call_id": call_id,
                                "tool_name": tool_name,
                                "tool_args": tool_args,
                                "preview_kind": preview.kind,
                                "preview_text": preview.text,
                                "agent_name": event.agent_name or self.agent.name,
                            }
                            collected_tools.append(tool_record)
                            tools_by_id[call_id] = tool_record
                            tool_started_at[call_id] = time.perf_counter()
                            await queue.put(("tool_start", dict(tool_record)))
                        elif event.type is EventType.TOOL_END:
                            tool_name = event.tool_name or "ferramenta"
                            call_id = event.tool_call_id or ""
                            tool_output = event.tool_output or ""
                            failed = _is_tool_output_failed(tool_output)
                            started = tool_started_at.pop(call_id, None)
                            duration_ms = round((time.perf_counter() - started) * 1000) if started is not None else None
                            if call_id in tools_by_id:
                                tools_by_id[call_id]["tool_output"] = tool_output
                                tools_by_id[call_id]["failed"] = failed
                                if duration_ms is not None:
                                    tools_by_id[call_id]["duration_ms"] = duration_ms
                            await queue.put(
                                (
                                    "tool_end",
                                    {
                                        "tool_call_id": call_id,
                                        "tool_name": tool_name,
                                        "tool_output": tool_output,
                                        "failed": failed,
                                        "duration_ms": duration_ms,
                                        "agent_name": event.agent_name or self.agent.name,
                                    },
                                )
                            )
                        elif event.type is EventType.FINAL:
                            had_final = True
                            final_text = event.text
                            final_agent_name = event.agent_name or self.agent.name
                            await queue.put(
                                (
                                    "final",
                                    {
                                        "text": event.text,
                                        "agent_name": final_agent_name,
                                    },
                                )
                            )
            except (AgentLimitError, StopIteration) as exc:
                self._persist_session()
                await queue.put(
                    (
                        "error",
                        {
                            "message": f"Limite atingido: {exc}",
                            "kind": "limit",
                            "rollback_message": self.agent.last_rollback_message,
                        },
                    )
                )
            except asyncio.CancelledError:
                if self.agent.n_turns == prev_turns:
                    del self.agent.messages[prev_msg_count:]
                    if self.session_data["history"]:
                        self.session_data["history"].pop()
                else:
                    self._persist_session()
                raise
            except Exception as exc:
                if self.agent.n_turns == prev_turns:
                    del self.agent.messages[prev_msg_count:]
                    if self.session_data["history"]:
                        self.session_data["history"].pop()
                else:
                    self._persist_session()
                await queue.put(
                    (
                        "error",
                        {
                            "message": _format_web_error(exc),
                            "kind": "runtime",
                            "rollback_message": self.agent.last_rollback_message,
                        },
                    )
                )
            else:
                if had_final:
                    entry: dict[str, Any] = {
                        "speaker": "agent",
                        "text": final_text,
                        "timestamp": datetime.now().isoformat(),
                        "agent_name": final_agent_name,
                    }
                    if collected_tools:
                        entry["tool_calls"] = collected_tools
                    self.session_data["history"].append(entry)
                    self._persist_session()
            finally:
                await queue.put(None)

        task = asyncio.create_task(_produce())
        try:
            yield ("status", {"phase": RunPhase.STREAMING.value, "message": "Executando turno do agente..."})
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            try:
                if self._pending_future is not None and not self._pending_future.done():
                    self._pending_future.cancel()
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                else:
                    with contextlib.suppress(asyncio.CancelledError):
                        task.result()
            finally:
                self._pending_approval = None
                self._pending_future = None
                self._active_queue = None
                self.phase = RunPhase.IDLE

        yield ("done", {"state": self.snapshot()})


class _ChatStreamRequest(BaseModel):
    message: str


class _ApprovalActionRequest(BaseModel):
    action: str
    reason: str | None = None


class _ThemeRequest(BaseModel):
    theme: str


class _AutoApproveRequest(BaseModel):
    enabled: bool


class _ProviderSwitchRequest(BaseModel):
    provider: str
    model: str | None = None


class _WorkspaceSwitchRequest(BaseModel):
    workspace: str


def create_app(
    controller: WebRuntimeController,
    *,
    static_dir: pathlib.Path | None = None,
) -> FastAPI:
    """Cria a aplicação FastAPI conectada a um WebRuntimeController."""
    resolved_static_dir = (
        pathlib.Path(static_dir)
        if static_dir is not None
        else pathlib.Path(__file__).resolve().parent / "web_assets"
    ).resolve()

    app = FastAPI(title="my_harness Web UI", version=_get_package_version())

    @app.get("/")
    async def index() -> FileResponse:
        index_path = resolved_static_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=503,
                detail="Interface web indisponível: arquivo index.html não encontrado.",
            )
        return FileResponse(index_path)

    def _serve_asset(base_dir: pathlib.Path, filename: str) -> FileResponse:
        if not filename or filename.startswith("/") or "\\" in filename:
            raise HTTPException(status_code=400, detail="Caminho estático inválido.")
        parts = pathlib.PurePosixPath(filename).parts
        if any(part in ("", ".", "..") for part in parts):
            raise HTTPException(status_code=400, detail="Caminho estático inválido.")
        candidate = (base_dir / pathlib.Path(*parts)).resolve()
        if not candidate.is_relative_to(base_dir) or candidate == base_dir:
            raise HTTPException(status_code=400, detail="Caminho estático fora do diretório permitido.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Arquivo estático não encontrado.")
        return FileResponse(candidate)

    @app.get("/static/{filename:path}")
    async def static_asset(filename: str) -> FileResponse:
        return _serve_asset(resolved_static_dir, filename)

    @app.get("/assets/{filename:path}")
    async def bundled_asset(filename: str) -> FileResponse:
        return _serve_asset(resolved_static_dir / "assets", filename)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "phase": controller.phase.value,
            "version": _get_package_version(),
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return controller.snapshot()

    @app.get("/api/workspace/tree")
    async def get_workspace_tree() -> dict[str, Any]:
        return {
            "root_name": controller.workspace_dir.name or str(controller.workspace_dir),
            "workspace": str(controller.workspace_dir),
            "entries": build_workspace_tree(controller.workspace_dir),
        }

    @app.get("/api/sessions")
    async def get_sessions() -> dict[str, Any]:
        return {
            "sessions": controller.list_sessions(),
            "active_session_id": controller.session_id,
        }

    @app.post("/api/sessions/new")
    async def create_session() -> dict[str, Any]:
        try:
            return controller.new_session()
        except RuntimeBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/select")
    async def select_session(session_id: str) -> dict[str, Any]:
        try:
            return controller.select_session(session_id)
        except RuntimeBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/chat/stream")
    async def chat_stream(payload: _ChatStreamRequest) -> StreamingResponse:
        try:
            stream = controller.stream_message(payload.message)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        async def _sse_events() -> AsyncIterator[str]:
            async with contextlib.aclosing(stream) as events:
                async for event_name, data in events:
                    encoded = json.dumps(data, ensure_ascii=False, default=str)
                    yield f"event: {event_name}\ndata: {encoded}\n\n"

        return StreamingResponse(
            _sse_events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/approvals/{approval_id}")
    async def resolve_approval(approval_id: str, payload: _ApprovalActionRequest) -> dict[str, Any]:
        try:
            decision = controller.resolve_approval(approval_id, payload.action, payload.reason)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ApprovalNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "action": decision.action.value}

    @app.post("/api/settings/theme")
    async def update_theme(payload: _ThemeRequest) -> dict[str, Any]:
        try:
            resolved, persisted = controller.set_theme(payload.theme)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "theme": resolved, "persisted": persisted}

    @app.post("/api/settings/auto-approve")
    async def update_auto_approve(payload: _AutoApproveRequest) -> dict[str, Any]:
        state = controller.set_auto_approve(payload.enabled)
        return {"ok": True, "state": state}

    @app.post("/api/settings/provider")
    async def update_provider(payload: _ProviderSwitchRequest) -> dict[str, Any]:
        try:
            state = controller.switch_provider(payload.provider, payload.model)
        except RuntimeBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "state": state}

    @app.post("/api/settings/workspace")
    async def update_workspace(payload: _WorkspaceSwitchRequest) -> dict[str, Any]:
        try:
            state = controller.switch_workspace(payload.workspace)
        except RuntimeBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, ProviderInitError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "state": state}

    @app.post("/api/undo")
    async def undo_turn() -> dict[str, Any]:
        try:
            return controller.undo_last_turn()
        except RuntimeBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return app


def parse_web_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Servidor web local para o SWE-Agent (my_harness).")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Endereço de bind do servidor HTTP (padrão: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Porta TCP do servidor HTTP (padrão: 8000).",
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
        help="Diretório de armazenamento das sessões.",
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
        choices=APPROVAL_MODES,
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
        "--theme",
        choices=WEB_THEME_NAMES,
        default=None,
        help="Tema visual da interface web (dark, light ou colorblind).",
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
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        default=False,
        help="Abre a interface web automaticamente no navegador padrão.",
    )
    return parser.parse_args(argv)


def cli(argv: list[str] | None = None) -> int:
    """Entrypoint síncrono do servidor web local de my_harness."""
    try:
        args = parse_web_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 1

    if args.port < 1 or args.port > 65535:
        print(f"Erro: porta inválida ({args.port}). Informe um valor entre 1 e 65535.", file=sys.stderr)
        return 1

    try:
        validate_run_limits(args.max_turns, args.max_cost)
    except ValueError as exc:
        print(f"Erro nos parâmetros: {exc}", file=sys.stderr)
        return 1

    if args.cwd is not None:
        work_dir = pathlib.Path(args.cwd).expanduser().resolve()
        if not work_dir.exists() or not work_dir.is_dir():
            print(f"Erro: diretório inválido em -C/--cwd: {args.cwd}", file=sys.stderr)
            return 1
    else:
        work_dir = pathlib.Path.cwd().resolve()

    try:
        load_runtime_env(env_file=args.env_file)
    except FileNotFoundError as exc:
        print(f"Erro ao carregar arquivo de ambiente: {exc}", file=sys.stderr)
        return 1

    options = RuntimeOptions(
        workspace_dir=work_dir,
        provider_name=args.provider,
        model_name=args.model,
        disabled_guardrails=args.disable_guardrail,
        checkpointing=args.checkpointing,
        auto_approve=args.auto_approve,
        approval_mode=args.approval_mode,
        allow_rules=args.allow_rules,
        deny_rules=args.deny_rules,
        ask_rules=args.ask_rules,
        session_id=args.session_id,
        sessions_dir=args.sessions_dir,
        max_turns=args.max_turns,
        max_cost=args.max_cost,
    )

    try:
        controller = WebRuntimeController(options, theme=args.theme)
    except (ProviderInitError, FileNotFoundError, ValueError) as exc:
        print(f"Erro ao inicializar a interface web: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Erro ao inicializar a interface web: {_format_web_error(exc)}", file=sys.stderr)
        return 1

    app = create_app(controller)
    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{browser_host}:{args.port}"
    print(f"my_harness Web UI disponível em {url} (workspace: {controller.workspace_dir})")

    timer: threading.Timer | None = None
    if args.open_browser:
        timer = threading.Timer(0.6, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    try:
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except KeyboardInterrupt:
        return 130
    finally:
        if timer is not None:
            timer.cancel()

    return 0


__all__ = [
    "AVAILABLE_PROVIDERS",
    "ApprovalNotFoundError",
    "DEFAULT_WEB_THEME",
    "PendingApproval",
    "RunPhase",
    "RuntimeBusyError",
    "ToolPreview",
    "WEB_THEME_NAMES",
    "WebRuntimeController",
    "build_tool_preview",
    "build_workspace_tree",
    "cli",
    "create_app",
    "default_web_config_path",
    "load_web_theme_preference",
    "parse_web_args",
    "save_web_theme_preference",
]


if __name__ == "__main__":
    raise SystemExit(cli())
