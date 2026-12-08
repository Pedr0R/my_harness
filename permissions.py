"""Sistema de permissões persistentes (`settings.json`) e modos de aprovação."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import fnmatch
import json
import os
import pathlib
import posixpath
import re
import shlex
import tempfile
from typing import Any, Mapping, Sequence


APPROVAL_MODES: tuple[str, ...] = ("default", "acceptEdits", "plan", "auto")

READ_ONLY_TOOLS: frozenset[str] = frozenset({"read_file", "grep", "list_dir", "find_files"})
EDIT_TOOLS: frozenset[str] = frozenset({"write_file", "search_replace", "apply_patch"})
PATH_TOOLS: frozenset[str] = frozenset(
    {"read_file", "write_file", "search_replace", "grep", "list_dir", "find_files"}
)

SOURCE_PRIORITY: dict[str, int] = {
    "cli": 0,
    "project": 1,
    "user": 2,
    "session": 3,
}

_SOURCE_LABELS: dict[str, str] = {
    "cli": "CLI",
    "project": "projeto",
    "user": "usuário",
    "session": "sessão",
    "default": "padrão",
    "mode": "modo",
}

_TOOL_NAME_RE = re.compile(r"^(?:\*|[A-Za-z_][A-Za-z0-9_-]*)$")
_TWO_TOKEN_COMMANDS = frozenset(
    {"git", "npm", "pnpm", "yarn", "uv", "pip", "cargo", "docker", "kubectl", "poetry", "gh"}
)
_CHAIN_TOKENS = ("&&", "||", "&", ";", "|", "`", "$(", ">", "<", "\n", "\r")
_UNSAFE_SUGGEST_CHARS = frozenset(";&|><`$\n\r()")


class ApprovalMode(str, Enum):
    """Modos nomeados de aprovação de chamadas de ferramentas."""

    DEFAULT = "default"
    ACCEPT_EDITS = "acceptEdits"
    PLAN = "plan"
    AUTO = "auto"


class PermissionEffect(str, Enum):
    """Efeito resultante da avaliação de regras de permissão."""

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


def _normalize_approval_mode(value: ApprovalMode | str) -> ApprovalMode:
    if isinstance(value, ApprovalMode):
        return value
    if isinstance(value, str):
        for mode in ApprovalMode:
            if value == mode.value:
                return mode
    valid = ", ".join(APPROVAL_MODES)
    raise ValueError(f"Modo de aprovação inválido: {value!r}. Opções válidas: {valid}.")


def parse_permission_rule(
    raw: str,
    effect: PermissionEffect,
    *,
    source: str = "user",
    origin_path: pathlib.Path | None = None,
) -> PermissionRule:
    """Analisa uma regra no formato ``tool`` ou ``tool(padrao)``."""
    if not isinstance(raw, str):
        raise ValueError(f"Regra de permissão deve ser string, recebido {type(raw).__name__}.")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Regra de permissão não pode ser vazia.")

    if "(" not in cleaned:
        if ")" in cleaned:
            raise ValueError(f"Regra de permissão inválida (parêntese inesperado): {raw!r}.")
        if not _TOOL_NAME_RE.match(cleaned):
            raise ValueError(f"Nome de ferramenta inválido na regra: {raw!r}.")
        return PermissionRule(
            effect=effect,
            raw=cleaned,
            tool=cleaned,
            pattern=None,
            source=source,
            origin_path=origin_path,
        )

    open_idx = cleaned.find("(")
    if not cleaned.endswith(")"):
        raise ValueError(f"Regra de permissão inválida (parêntese não fechado): {raw!r}.")

    tool_name = cleaned[:open_idx].strip()
    pattern = cleaned[open_idx + 1 : -1].strip()
    if not tool_name or not _TOOL_NAME_RE.match(tool_name):
        raise ValueError(f"Nome de ferramenta inválido na regra: {raw!r}.")
    if not pattern:
        raise ValueError(f"Padrão vazio entre parênteses na regra: {raw!r}.")

    return PermissionRule(
        effect=effect,
        raw=f"{tool_name}({pattern})",
        tool=tool_name,
        pattern=pattern,
        source=source,
        origin_path=origin_path,
    )


def _normalize_path_for_glob(
    path_str: str,
    *,
    workspace_dir: pathlib.Path | None = None,
) -> str:
    raw = path_str.strip()
    posix = raw.replace("\\", "/")
    if workspace_dir is not None:
        try:
            ws_resolved = pathlib.Path(workspace_dir).resolve()
            candidate = pathlib.Path(posix)
            resolved = candidate.resolve() if candidate.is_absolute() else (ws_resolved / candidate).resolve()
            rel = resolved.relative_to(ws_resolved)
            rel_posix = rel.as_posix()
            return "." if rel_posix == "" else rel_posix
        except (OSError, ValueError):
            pass

    is_abs = posix.startswith("/") or (len(posix) >= 2 and posix[1] == ":" and posix[0].isalpha())
    if is_abs:
        return posixpath.normpath(posix)

    normalized = posixpath.normpath(posix)
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _compile_glob_regex(
    pattern: str,
    *,
    case_sensitive: bool | None = None,
) -> re.Pattern[str]:
    norm_pat = pattern.strip().replace("\\", "/")
    while norm_pat.startswith("./"):
        norm_pat = norm_pat[2:]
    if norm_pat.endswith("/") and norm_pat != "/":
        norm_pat = norm_pat.rstrip("/")

    parts: list[str] = ["^"]
    i = 0
    n = len(norm_pat)
    while i < n:
        if norm_pat.startswith("**/", i):
            parts.append("(?:[^/]+/)*")
            i += 3
            continue
        if norm_pat.startswith("/**", i):
            parts.append("(?:/.*)?")
            i += 3
            continue
        if norm_pat.startswith("**", i):
            parts.append(".*")
            i += 2
            continue
        ch = norm_pat[i]
        if ch == "*":
            parts.append("[^/]*")
        elif ch == "?":
            parts.append("[^/]")
        else:
            parts.append(re.escape(ch))
        i += 1
    parts.append("$")
    effective_case_sensitive = (os.name != "nt") if case_sensitive is None else case_sensitive
    flags = 0 if effective_case_sensitive else re.IGNORECASE
    return re.compile("".join(parts), flags)


def match_path_glob(
    path_str: str,
    pattern: str,
    *,
    workspace_dir: pathlib.Path | None = None,
    case_sensitive: bool | None = None,
) -> bool:
    """Compara um caminho de arquivo/diretório contra um glob estilo ``docs/**``."""
    cleaned_pat = pattern.strip()
    if cleaned_pat in ("*", "**"):
        return True
    target = _normalize_path_for_glob(path_str, workspace_dir=workspace_dir)
    regex = _compile_glob_regex(cleaned_pat, case_sensitive=case_sensitive)
    return regex.match(target) is not None


def _scan_shell_command(
    cmd: str,
    *,
    is_windows: bool | None = None,
) -> tuple[bool, list[str]]:
    """Detecta operadores de encadeamento/redirecionamento/subshell e extrai segmentos."""
    windows = (os.name == "nt") if is_windows is None else is_windows
    has_chaining = False
    segments: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    in_redir = False
    i = 0
    n = len(cmd)

    def _append_char(c: str) -> None:
        if not in_redir:
            current.append(c)

    def _flush_segment() -> None:
        nonlocal in_redir
        seg = "".join(current).strip()
        if seg:
            segments.append(seg)
        current.clear()
        in_redir = False

    while i < n:
        ch = cmd[i]

        if in_single:
            if ch == "'":
                in_single = False
            _append_char(ch)
            i += 1
            continue

        if not windows and ch == "\\" and i + 1 < n:
            _append_char(ch)
            _append_char(cmd[i + 1])
            i += 2
            continue

        if in_double:
            if ch == '"':
                in_double = False
            elif ch == "`" or (ch == "$" and i + 1 < n and cmd[i + 1] == "("):
                has_chaining = True
            _append_char(ch)
            i += 1
            continue

        if not windows and ch == "'":
            in_single = True
            _append_char(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            _append_char(ch)
            i += 1
            continue

        if ch == "`" or (ch == "$" and i + 1 < n and cmd[i + 1] == "("):
            has_chaining = True
            _append_char(ch)
            i += 1
            continue

        if cmd.startswith("&&", i) or cmd.startswith("||", i):
            has_chaining = True
            _flush_segment()
            i += 2
            continue

        if ch in ("&", ";", "|", "\n", "\r"):
            has_chaining = True
            _flush_segment()
            i += 1
            continue

        if ch in (">", "<"):
            has_chaining = True
            in_redir = True
            i += 1
            continue

        _append_char(ch)
        i += 1

    if in_single or in_double:
        has_chaining = True

    _flush_segment()
    return has_chaining, segments


def match_bash_pattern(
    cmd: str,
    pattern: str,
    *,
    allow_chaining: bool,
    is_windows: bool | None = None,
) -> bool:
    """Compara um comando shell contra um padrão estilo ``git status*``."""
    windows = (os.name == "nt") if is_windows is None else is_windows
    cleaned_cmd = cmd.strip()
    cleaned_pat = pattern.strip()
    has_chaining, segments = _scan_shell_command(cleaned_cmd, is_windows=windows)
    if cleaned_pat in ("*", "**"):
        return True if allow_chaining else not has_chaining

    def _match(text: str, pat: str) -> bool:
        if windows:
            return fnmatch.fnmatchcase(text.lower(), pat.lower())
        return fnmatch.fnmatchcase(text, pat)

    if not allow_chaining:
        pattern_has_chain = any(tok in cleaned_pat for tok in _CHAIN_TOKENS)
        if has_chaining and not pattern_has_chain:
            return False
        return _match(cleaned_cmd, cleaned_pat)

    if _match(cleaned_cmd, cleaned_pat):
        return True
    return any(_match(seg, cleaned_pat) for seg in segments)


def _extract_apply_patch_paths(args: Mapping[str, Any]) -> list[str]:
    raw_patch = args.get("patch")
    if not isinstance(raw_patch, str) or not raw_patch.strip():
        return []
    from tools.patch import PatchError, extract_patch_paths, extract_raw_header_paths

    try:
        return extract_patch_paths(raw_patch)
    except PatchError:
        return extract_raw_header_paths(raw_patch)


@dataclass(frozen=True)
class PermissionRule:
    """Regra individual de permissão com origem rastreável."""

    effect: PermissionEffect
    raw: str
    tool: str
    pattern: str | None
    source: str
    origin_path: pathlib.Path | None = None

    def matches(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        workspace_dir: pathlib.Path | None = None,
    ) -> bool:
        if self.tool != "*" and self.tool != tool_name:
            return False
        if self.pattern is None:
            return True

        if tool_name == "bash":
            cmd = str(args.get("cmd", ""))
            return match_bash_pattern(
                cmd,
                self.pattern,
                allow_chaining=(self.effect is not PermissionEffect.ALLOW),
            )

        if tool_name in PATH_TOOLS:
            raw_path = args.get("path")
            target = "." if raw_path is None else str(raw_path)
            return match_path_glob(target, self.pattern, workspace_dir=workspace_dir)

        if tool_name == "apply_patch":
            paths = _extract_apply_patch_paths(args)
            if self.effect is PermissionEffect.ALLOW:
                return bool(paths) and all(
                    match_path_glob(p, self.pattern, workspace_dir=workspace_dir) for p in paths
                )
            if not paths:
                return self.pattern in ("*", "**")
            return any(match_path_glob(p, self.pattern, workspace_dir=workspace_dir) for p in paths)

        if self.pattern in ("*", "**"):
            return True
        if tool_name == "spawn_subagent":
            candidate = str(args.get("task", ""))
            return fnmatch.fnmatchcase(candidate, self.pattern)

        serialized = " ".join(f"{k}={args[k]}" for k in sorted(args))
        return fnmatch.fnmatchcase(serialized, self.pattern)


@dataclass(frozen=True)
class PermissionEvaluation:
    """Resultado da avaliação de permissão antes da execução de uma ferramenta."""

    effect: PermissionEffect
    reason: str
    matched_rule: PermissionRule | None = None
    source: str = "mode"


def default_user_settings_path(home_dir: pathlib.Path | None = None) -> pathlib.Path:
    base = pathlib.Path(home_dir) if home_dir is not None else pathlib.Path.home()
    return base / ".myhns" / "settings.json"


def default_project_settings_path(workspace_dir: pathlib.Path | None = None) -> pathlib.Path:
    base = pathlib.Path(workspace_dir).resolve() if workspace_dir is not None else pathlib.Path.cwd().resolve()
    return base / ".myhns" / "settings.json"


def _clean_rule_token(token: str) -> str:
    cleaned = token.strip().strip("\"'")
    out: list[str] = []
    for ch in cleaned:
        if ch in _UNSAFE_SUGGEST_CHARS:
            break
        out.append(ch)
    return "".join(out)


def suggest_permission_rule(
    tool_name: str,
    args: Mapping[str, Any],
    *,
    workspace_dir: pathlib.Path | None = None,
) -> str:
    """Gera uma regra sugerida para salvar quando o usuário escolhe 'a' (sempre permitir)."""
    if tool_name == "bash":
        cmd = str(args.get("cmd", "")).strip()
        if not cmd:
            return "bash(*)"
        _, segments = _scan_shell_command(cmd)
        first_seg = segments[0] if segments else cmd
        try:
            tokens = shlex.split(first_seg, posix=(os.name != "nt"))
        except ValueError:
            tokens = first_seg.split()
        if not tokens:
            return "bash(*)"
        head = _clean_rule_token(tokens[0])
        if not head:
            return "bash(*)"
        head_base = pathlib.Path(head).stem.lower()
        if head_base in ("python", "python3", "py") and len(tokens) >= 3 and tokens[1] == "-m":
            mod = _clean_rule_token(tokens[2])
            if mod and not mod.startswith("-"):
                return f"bash({head} -m {mod}*)"
        if head_base in _TWO_TOKEN_COMMANDS and len(tokens) >= 2:
            sub = _clean_rule_token(tokens[1])
            if sub and not sub.startswith("-"):
                return f"bash({head} {sub}*)"
        return f"bash({head}*)"

    if tool_name in PATH_TOOLS:
        raw_path = args.get("path")
        target = "." if raw_path is None else _normalize_path_for_glob(str(raw_path), workspace_dir=workspace_dir)
        return f"{tool_name}({target})"

    if tool_name == "apply_patch":
        paths = _extract_apply_patch_paths(args)
        if len(paths) == 1:
            target = _normalize_path_for_glob(paths[0], workspace_dir=workspace_dir)
            return f"apply_patch({target})"
        return "apply_patch"

    return tool_name


class PermissionManager:
    """Gerencia regras persistentes e modos de aprovação com precedência explícita."""

    def __init__(
        self,
        *,
        mode: ApprovalMode = ApprovalMode.DEFAULT,
        mode_source: str = "default",
        mode_origin_path: pathlib.Path | None = None,
        rules: Sequence[PermissionRule] = (),
        workspace_dir: pathlib.Path | None = None,
        user_settings_path: pathlib.Path | None = None,
        project_settings_path: pathlib.Path | None = None,
        errors: Sequence[str] = (),
        loaded_sources: Sequence[tuple[str, pathlib.Path]] = (),
        _parent: PermissionManager | None = None,
    ) -> None:
        self.mode: ApprovalMode = _normalize_approval_mode(mode)
        self.mode_source: str = mode_source
        self.mode_origin_path: pathlib.Path | None = mode_origin_path
        self.rules: list[PermissionRule] = list(rules)
        self.workspace_dir: pathlib.Path | None = (
            pathlib.Path(workspace_dir).resolve() if workspace_dir is not None else None
        )
        self.user_settings_path: pathlib.Path = (
            pathlib.Path(user_settings_path)
            if user_settings_path is not None
            else default_user_settings_path()
        )
        self.project_settings_path: pathlib.Path = (
            pathlib.Path(project_settings_path)
            if project_settings_path is not None
            else default_project_settings_path(self.workspace_dir)
        )
        self.errors: list[str] = list(errors)
        self.loaded_sources: list[tuple[str, pathlib.Path]] = list(loaded_sources)
        self._parent: PermissionManager | None = _parent

    def _ordered_rules(self, effect: PermissionEffect) -> list[PermissionRule]:
        matching = [r for r in self.rules if r.effect is effect]
        return sorted(matching, key=lambda r: SOURCE_PRIORITY.get(r.source, 99))

    def evaluate(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        require_approval: Sequence[str] | frozenset[str] | set[str] = (),
    ) -> PermissionEvaluation:
        """Avalia uma chamada seguindo ``deny > plan > ask > allow > modo``."""
        for rule in self._ordered_rules(PermissionEffect.DENY):
            if rule.matches(tool_name, args, workspace_dir=self.workspace_dir):
                return PermissionEvaluation(
                    effect=PermissionEffect.DENY,
                    reason=f"Bloqueado pela regra deny '{rule.raw}' (origem: {rule.source}).",
                    matched_rule=rule,
                    source=rule.source,
                )

        if self.mode is ApprovalMode.PLAN and tool_name not in READ_ONLY_TOOLS:
            return PermissionEvaluation(
                effect=PermissionEffect.DENY,
                reason=f"Modo 'plan' (somente leitura) bloqueia a ferramenta '{tool_name}'.",
                matched_rule=None,
                source=self.mode_source,
            )

        for rule in self._ordered_rules(PermissionEffect.ASK):
            if rule.matches(tool_name, args, workspace_dir=self.workspace_dir):
                return PermissionEvaluation(
                    effect=PermissionEffect.ASK,
                    reason=f"Confirmação exigida pela regra ask '{rule.raw}' (origem: {rule.source}).",
                    matched_rule=rule,
                    source=rule.source,
                )

        for rule in self._ordered_rules(PermissionEffect.ALLOW):
            if rule.matches(tool_name, args, workspace_dir=self.workspace_dir):
                return PermissionEvaluation(
                    effect=PermissionEffect.ALLOW,
                    reason=f"Permitido pela regra allow '{rule.raw}' (origem: {rule.source}).",
                    matched_rule=rule,
                    source=rule.source,
                )

        if self.mode is ApprovalMode.AUTO:
            return PermissionEvaluation(
                effect=PermissionEffect.ALLOW,
                reason="Permitido pelo modo 'auto'.",
                source=self.mode_source,
            )

        if self.mode is ApprovalMode.ACCEPT_EDITS and tool_name in EDIT_TOOLS:
            return PermissionEvaluation(
                effect=PermissionEffect.ALLOW,
                reason=f"Permitido pelo modo 'acceptEdits' para '{tool_name}'.",
                source=self.mode_source,
            )

        if tool_name not in require_approval:
            return PermissionEvaluation(
                effect=PermissionEffect.ALLOW,
                reason=f"Ferramenta '{tool_name}' não requer aprovação no modo '{self.mode.value}'.",
                source=self.mode_source,
            )

        return PermissionEvaluation(
            effect=PermissionEffect.ASK,
            reason=f"Confirmação manual requerida pelo modo '{self.mode.value}'.",
            source=self.mode_source,
        )

    def set_mode(
        self,
        mode: ApprovalMode | str,
        *,
        source: str = "session",
        origin_path: pathlib.Path | None = None,
    ) -> ApprovalMode:
        normalized = _normalize_approval_mode(mode)
        self.mode = normalized
        self.mode_source = source
        self.mode_origin_path = origin_path
        return normalized

    def add_rule(
        self,
        raw: str,
        effect: PermissionEffect,
        *,
        source: str = "session",
        origin_path: pathlib.Path | None = None,
    ) -> PermissionRule:
        rule = parse_permission_rule(raw, effect, source=source, origin_path=origin_path)
        self.rules.append(rule)
        return rule

    def save_rule(
        self,
        raw: str,
        effect: PermissionEffect,
        *,
        scope: str = "project",
    ) -> pathlib.Path:
        """Persiste uma nova regra em ``settings.json`` de forma atômica sem destruir outras chaves."""
        if scope == "project":
            target_path = self.project_settings_path
        elif scope == "user":
            target_path = self.user_settings_path
        else:
            raise ValueError(f"Escopo inválido para salvar permissão: {scope!r}. Use 'project' ou 'user'.")

        rule = parse_permission_rule(raw, effect, source=scope, origin_path=target_path)

        data: dict[str, Any] = {}
        if target_path.exists():
            try:
                loaded = json.loads(target_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Arquivo de configurações '{target_path}' inválido ou ilegível: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"Arquivo de configurações '{target_path}' deve conter um objeto JSON.")
            data = loaded

        raw_perms = data.get("permissions")
        if raw_perms is None:
            perms: dict[str, Any] = {}
        elif isinstance(raw_perms, dict):
            perms = dict(raw_perms)
        else:
            raise ValueError(f"Campo 'permissions' em '{target_path}' deve ser um objeto JSON.")

        key = effect.value
        raw_list = perms.get(key)
        if raw_list is None:
            items: list[str] = []
        elif isinstance(raw_list, list):
            items = list(raw_list)
        else:
            raise ValueError(f"Campo 'permissions.{key}' em '{target_path}' deve ser uma lista.")

        if rule.raw not in items:
            items.append(rule.raw)
        perms[key] = items
        data["permissions"] = perms

        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".settings-", suffix=".tmp", dir=str(target_path.parent))
        tmp_path = pathlib.Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_path, target_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        seen = {id(self)}
        targets: list[PermissionManager] = [self]
        ancestor = self._parent
        while ancestor is not None and id(ancestor) not in seen:
            seen.add(id(ancestor))
            targets.append(ancestor)
            ancestor = ancestor._parent

        for mgr in targets:
            if not any(
                existing.effect is rule.effect
                and existing.raw == rule.raw
                and existing.source == rule.source
                for existing in mgr.rules
            ):
                mgr.rules.append(rule)
        return target_path

    def clone_for_workspace(self, workspace_dir: pathlib.Path | None) -> PermissionManager:
        """Cria cópia ligada a outro workspace (ex.: subagente em git worktree)."""
        return PermissionManager(
            mode=self.mode,
            mode_source=self.mode_source,
            mode_origin_path=self.mode_origin_path,
            rules=self.rules,
            workspace_dir=workspace_dir,
            user_settings_path=self.user_settings_path,
            project_settings_path=self.project_settings_path,
            errors=self.errors,
            loaded_sources=self.loaded_sources,
            _parent=self,
        )

    def format_summary(self) -> list[str]:
        """Formata o estado efetivo do modo, arquivos e regras com suas origens."""
        mode_origin = _SOURCE_LABELS.get(self.mode_source, self.mode_source)
        if self.mode_origin_path is not None:
            mode_origin = f"{mode_origin}: {self.mode_origin_path}"

        lines = [f"Modo ativo: {self.mode.value} (origem: {mode_origin})"]
        user_state = "carregado" if self.user_settings_path.is_file() else "ausente"
        proj_state = "carregado" if self.project_settings_path.is_file() else "ausente"
        lines.append(f"Usuário: {self.user_settings_path} ({user_state})")
        lines.append(f"Projeto: {self.project_settings_path} ({proj_state})")

        if self.errors:
            for err in self.errors:
                lines.append(f"Aviso: {err}")

        any_rule = False
        for effect in (PermissionEffect.DENY, PermissionEffect.ASK, PermissionEffect.ALLOW):
            ordered = self._ordered_rules(effect)
            if not ordered:
                continue
            any_rule = True
            lines.append(f"[{effect.value}]")
            for rule in ordered:
                src_label = _SOURCE_LABELS.get(rule.source, rule.source)
                origin = f"{src_label} ({rule.origin_path})" if rule.origin_path else src_label
                lines.append(f"  - {rule.raw}  [origem: {origin}]")

        if not any_rule:
            lines.append("Nenhuma regra explícita configurada (usando apenas o modo ativo).")
        return lines


def _read_settings_file(
    path: pathlib.Path,
    *,
    source: str,
    errors: list[str],
) -> tuple[ApprovalMode | None, list[PermissionRule]]:
    if not path.exists():
        return None, []

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        errors.append(f"Não foi possível ler configurações ({source}) em '{path}': {exc}")
        return None, []

    try:
        data = json.loads(raw_text)
    except ValueError as exc:
        errors.append(f"JSON inválido em configurações ({source}) '{path}': {exc}")
        return None, []

    if not isinstance(data, dict):
        errors.append(f"Configurações ({source}) em '{path}' devem ser um objeto JSON no nível raiz.")
        return None, []

    parsed_mode: ApprovalMode | None = None
    raw_mode = data.get("approval_mode")
    raw_perms = data.get("permissions")

    if raw_mode is None and isinstance(raw_perms, dict):
        raw_mode = raw_perms.get("defaultMode", raw_perms.get("mode"))

    if raw_mode is not None:
        try:
            parsed_mode = _normalize_approval_mode(raw_mode)
        except ValueError as exc:
            errors.append(f"Em '{path}' ({source}): {exc}")

    parsed_rules: list[PermissionRule] = []
    if raw_perms is None:
        return parsed_mode, parsed_rules
    if not isinstance(raw_perms, dict):
        errors.append(f"Campo 'permissions' inválido em '{path}' ({source}): esperado objeto JSON.")
        return parsed_mode, parsed_rules

    for effect in (PermissionEffect.DENY, PermissionEffect.ASK, PermissionEffect.ALLOW):
        entries = raw_perms.get(effect.value)
        if entries is None:
            continue
        if not isinstance(entries, list):
            errors.append(
                f"Campo 'permissions.{effect.value}' inválido em '{path}' ({source}): esperado lista."
            )
            continue
        for entry in entries:
            try:
                parsed_rules.append(
                    parse_permission_rule(entry, effect, source=source, origin_path=path)
                )
            except ValueError as exc:
                errors.append(f"Regra ignorada em '{path}' ({source}): {exc}")

    return parsed_mode, parsed_rules


def load_permissions(
    *,
    workspace_dir: str | pathlib.Path | None = None,
    cli_mode: ApprovalMode | str | None = None,
    cli_allow: Sequence[str] | None = None,
    cli_deny: Sequence[str] | None = None,
    cli_ask: Sequence[str] | None = None,
    user_settings_path: str | pathlib.Path | None = None,
    project_settings_path: str | pathlib.Path | None = None,
    home_dir: pathlib.Path | None = None,
) -> PermissionManager:
    """Carrega regras e modo com precedência: flags de CLI > projeto > usuário."""
    resolved_ws = pathlib.Path(workspace_dir).resolve() if workspace_dir is not None else pathlib.Path.cwd().resolve()
    user_path = (
        pathlib.Path(user_settings_path)
        if user_settings_path is not None
        else default_user_settings_path(home_dir)
    )
    project_path = (
        pathlib.Path(project_settings_path)
        if project_settings_path is not None
        else default_project_settings_path(resolved_ws)
    )

    errors: list[str] = []
    rules: list[PermissionRule] = []
    loaded_sources: list[tuple[str, pathlib.Path]] = []

    active_mode = ApprovalMode.DEFAULT
    mode_source = "default"
    mode_origin: pathlib.Path | None = None

    user_mode, user_rules = _read_settings_file(user_path, source="user", errors=errors)
    if user_path.exists():
        loaded_sources.append(("user", user_path))
    rules.extend(user_rules)
    if user_mode is not None:
        active_mode = user_mode
        mode_source = "user"
        mode_origin = user_path

    if project_path.resolve() != user_path.resolve():
        proj_mode, proj_rules = _read_settings_file(project_path, source="project", errors=errors)
        if project_path.exists():
            loaded_sources.append(("project", project_path))
        rules.extend(proj_rules)
        if proj_mode is not None:
            active_mode = proj_mode
            mode_source = "project"
            mode_origin = project_path

    for effect, raw_items in (
        (PermissionEffect.DENY, cli_deny or ()),
        (PermissionEffect.ASK, cli_ask or ()),
        (PermissionEffect.ALLOW, cli_allow or ()),
    ):
        for raw_item in raw_items:
            try:
                rules.append(parse_permission_rule(raw_item, effect, source="cli"))
            except ValueError as exc:
                errors.append(f"Regra CLI ignorada: {exc}")

    if cli_mode is not None:
        try:
            active_mode = _normalize_approval_mode(cli_mode)
            mode_source = "cli"
            mode_origin = None
        except ValueError as exc:
            errors.append(f"Flag CLI inválida: {exc}")

    return PermissionManager(
        mode=active_mode,
        mode_source=mode_source,
        mode_origin_path=mode_origin,
        rules=rules,
        workspace_dir=resolved_ws,
        user_settings_path=user_path,
        project_settings_path=project_path,
        errors=errors,
        loaded_sources=loaded_sources,
    )


__all__ = [
    "APPROVAL_MODES",
    "ApprovalMode",
    "EDIT_TOOLS",
    "PATH_TOOLS",
    "PermissionEvaluation",
    "PermissionEffect",
    "PermissionManager",
    "PermissionRule",
    "READ_ONLY_TOOLS",
    "SOURCE_PRIORITY",
    "default_project_settings_path",
    "default_user_settings_path",
    "load_permissions",
    "match_bash_pattern",
    "match_path_glob",
    "parse_permission_rule",
    "suggest_permission_rule",
]
