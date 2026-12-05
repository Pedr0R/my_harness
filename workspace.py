from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
import functools
import os
import pathlib
import shutil
import subprocess
import tempfile
from types import TracebackType
from typing import Callable


SENSITIVE_DIRS: frozenset[str] = frozenset({".git", ".ssh", ".gnupg", ".aws"})

SENSITIVE_KEY_FILES: frozenset[str] = frozenset(
    {"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"}
)

SENSITIVE_KEY_SUFFIXES: frozenset[str] = frozenset({".pem", ".key"})


def _check_sensitive_dir(rel_parts: tuple[str, ...], _filename: str, _suffix: str) -> str | None:
    if any(part in SENSITIVE_DIRS for part in rel_parts):
        return "Blocked by path sandbox (sensitive path)."
    return None


def _check_env_file(_rel_parts: tuple[str, ...], filename: str, _suffix: str) -> str | None:
    if filename == ".env" or filename.startswith(".env."):
        return "Blocked by path sandbox (sensitive path)."
    return None


def _check_private_key(_rel_parts: tuple[str, ...], filename: str, suffix: str) -> str | None:
    if filename in SENSITIVE_KEY_FILES or suffix in SENSITIVE_KEY_SUFFIXES:
        return "Blocked by path sandbox (sensitive path)."
    return None


SENSITIVE_PATH_CHECKS: tuple[Callable[[tuple[str, ...], str, str], str | None], ...] = (
    _check_sensitive_dir,
    _check_env_file,
    _check_private_key,
)


def is_sensitive_path(resolved: pathlib.Path, root: pathlib.Path) -> str | None:
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return "Blocked by path sandbox (outside workspace)."

    lower_parts = tuple(part.lower() for part in rel.parts)
    lower_name = rel.name.lower()
    lower_suffix = rel.suffix.lower()

    for check in SENSITIVE_PATH_CHECKS:
        reason = check(lower_parts, lower_name, lower_suffix)
        if reason is not None:
            return reason

    return None


class CheckpointState(str, Enum):
    """Estados explícitos do ciclo de vida de um checkpoint de workspace."""

    IDLE = "idle"
    ACTIVE = "active"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class CheckpointResult:
    """Resultado estruturado de operações de confirmação ou rollback."""

    ok: bool
    active: bool
    message: str
    restored_files: int = 0
    removed_files: int = 0


def _normalize_excluded_dirs(excluded_dirs: frozenset[str]) -> frozenset[str]:
    normalized: set[str] = set()
    for item in excluded_dirs:
        cleaned = item.replace("\\", "/").strip("/")
        if cleaned:
            normalized.add(cleaned)
    return frozenset(normalized)


@functools.lru_cache(maxsize=1)
def _resolve_git_executable() -> str:
    """Resolve o binário Git direto no Windows (mingw64/bin/git.exe) para evitar o overhead do wrapper cmd/git.exe."""
    git_path = shutil.which("git")
    if not git_path:
        return "git"
    if os.name == "nt":
        resolved = pathlib.Path(git_path).resolve()
        if resolved.parent.name.lower() == "cmd":
            direct = resolved.parent.parent / "mingw64" / "bin" / "git.exe"
            if direct.is_file():
                return str(direct)
    return git_path


def _find_git_repo(start_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path] | None:
    """Localiza a raiz do repositório Git e o diretório .git sem iniciar subprocessos."""
    try:
        resolved = start_dir.resolve()
    except OSError:
        return None
    if not resolved.is_dir():
        return None

    for candidate in (resolved, *resolved.parents):
        dot_git = candidate / ".git"
        if dot_git.is_dir():
            if (dot_git / "HEAD").is_file():
                return candidate, dot_git
            continue
        if dot_git.is_file():
            try:
                first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            except (OSError, IndexError):
                continue
            if first_line.lower().startswith("gitdir:"):
                raw_target = first_line.split(":", 1)[1].strip()
                git_dir = pathlib.Path(raw_target)
                if not git_dir.is_absolute():
                    git_dir = (candidate / git_dir).resolve()
                else:
                    git_dir = git_dir.resolve()
                if (git_dir / "HEAD").is_file():
                    return candidate, git_dir
    return None


def _is_excluded_path(rel_path: str, excluded_dirs: frozenset[str]) -> bool:
    parts = pathlib.PurePosixPath(rel_path).parts
    if not parts:
        return False
    if parts[0] == ".git":
        return True
    for excluded in excluded_dirs:
        if "/" in excluded:
            if rel_path == excluded or rel_path.startswith(f"{excluded}/"):
                return True
        elif excluded == parts[0] or excluded in parts[:-1]:
            return True
    return False


def _prune_empty_parents(
    file_path: pathlib.Path,
    stop_root: pathlib.Path,
    excluded_dirs: frozenset[str],
) -> None:
    parent = file_path.parent
    while parent != stop_root and parent.is_relative_to(stop_root):
        if parent.name == ".git" or parent.name in excluded_dirs:
            break
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _build_exclude_pathspecs(excluded_dirs: frozenset[str]) -> list[str]:
    return [f":(exclude,glob)**/{d}/**" for d in sorted(excluded_dirs)]


def _run_git_command(
    args: list[str],
    *,
    cwd: pathlib.Path | None,
    index_file: pathlib.Path | None = None,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    env: dict[str, str] | None = None
    if index_file is not None:
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(index_file)
    return subprocess.run(
        [_resolve_git_executable(), *args],
        cwd=cwd,
        env=env,
        input=input_bytes,
        capture_output=True,
        check=False,
    )


class WorkspaceCheckpoint:
    """Snapshot e rollback idempotente de workspace usando Git tree plumbing com GIT_INDEX_FILE temporário."""

    def __init__(
        self,
        root_dir: str | pathlib.Path | None = None,
        excluded_dirs: frozenset[str] = frozenset({".sessions"}),
    ) -> None:
        self._root_dir: pathlib.Path | None = pathlib.Path(root_dir) if root_dir is not None else None
        self.excluded_dirs: frozenset[str] = _normalize_excluded_dirs(frozenset(excluded_dirs))
        self.state: CheckpointState = CheckpointState.IDLE
        self.repo_root: pathlib.Path | None = None
        self._git_dir: pathlib.Path | None = None
        self.snapshot_tree_sha: str | None = None
        self._snapshot_files: frozenset[str] | None = None
        self._original_index_bytes: bytes | None = None
        self._original_index_tree: str | None = None

    @property
    def is_active(self) -> bool:
        return self.state is CheckpointState.ACTIVE

    @property
    def snapshot_files(self) -> frozenset[str]:
        if self._snapshot_files is not None:
            return self._snapshot_files
        if self.snapshot_tree_sha is None or self.repo_root is None:
            return frozenset()
        res = self._run_git(["ls-tree", "-r", "--name-only", "-z", self.snapshot_tree_sha])
        if res.returncode != 0:
            return frozenset()
        files = frozenset(p for p in res.stdout.decode("utf-8").split("\0") if p)
        self._snapshot_files = files
        return files

    @property
    def original_index_tree(self) -> str | None:
        if self._original_index_tree is not None:
            return self._original_index_tree
        if self._original_index_bytes is None or self.repo_root is None:
            return None
        with tempfile.TemporaryDirectory(prefix="my_harness_idx_") as tmp_dir:
            orig_index = pathlib.Path(tmp_dir) / "index"
            orig_index.write_bytes(self._original_index_bytes)
            res = self._run_git(["write-tree"], index_file=orig_index)
            if res.returncode != 0:
                return None
            tree_sha = res.stdout.decode("utf-8").strip()
            self._original_index_tree = tree_sha or None
            return self._original_index_tree

    def _run_git(
        self,
        args: list[str],
        *,
        index_file: pathlib.Path | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        return _run_git_command(args, cwd=self.repo_root, index_file=index_file)

    def _exclude_pathspecs(self) -> list[str]:
        return _build_exclude_pathspecs(self.excluded_dirs)

    def snapshot(self) -> bool:
        """Captura uma árvore Git imutável do estado atual do workspace sem alterar .git/index ou git stash."""
        start_dir = self._root_dir if self._root_dir is not None else pathlib.Path.cwd()
        found = _find_git_repo(start_dir)
        if found is None:
            self.state = CheckpointState.UNAVAILABLE
            return False

        self.repo_root, self._git_dir = found
        self._snapshot_files = None
        self._original_index_tree = None

        real_index = self._git_dir / "index"
        try:
            self._original_index_bytes = real_index.read_bytes() if real_index.is_file() else None
        except OSError:
            self.state = CheckpointState.UNAVAILABLE
            return False

        try:
            with tempfile.TemporaryDirectory(prefix="my_harness_cp_") as tmp_dir:
                temp_index = pathlib.Path(tmp_dir) / "index"
                if self._original_index_bytes is not None:
                    temp_index.write_bytes(self._original_index_bytes)

                add_cmd = ["add", "-A", "--", ".", *self._exclude_pathspecs()]
                add_res = self._run_git(add_cmd, index_file=temp_index)
                if add_res.returncode != 0:
                    self.state = CheckpointState.UNAVAILABLE
                    return False

                tree_res = self._run_git(["write-tree"], index_file=temp_index)
                if tree_res.returncode != 0:
                    self.state = CheckpointState.UNAVAILABLE
                    return False

                tree_sha = tree_res.stdout.decode("utf-8").strip()
                if not tree_sha:
                    self.state = CheckpointState.UNAVAILABLE
                    return False
        except (FileNotFoundError, OSError):
            self.state = CheckpointState.UNAVAILABLE
            return False

        self.snapshot_tree_sha = tree_sha
        self.state = CheckpointState.ACTIVE
        return True

    def commit(self) -> CheckpointResult:
        """Marca o checkpoint como concluído preservando o snapshot para /undo manual."""
        if self.snapshot_tree_sha is None:
            return CheckpointResult(
                ok=False,
                active=False,
                message="Nenhum checkpoint ativo.",
            )
        self.state = CheckpointState.COMMITTED
        return CheckpointResult(
            ok=True,
            active=True,
            message=f"Checkpoint confirmado ({self.snapshot_tree_sha[:8]}).",
        )

    def rollback(self) -> CheckpointResult:
        """Restaura de forma idempotente arquivos do workspace e o índice Git para o snapshot capturado."""
        if self.snapshot_tree_sha is None or self.repo_root is None or self._git_dir is None:
            return CheckpointResult(
                ok=False,
                active=False,
                message="Nenhum checkpoint ativo.",
            )

        try:
            expected_files = self.snapshot_files
            ls_res = self._run_git(["ls-files", "--cached", "--others", "--exclude-standard", "-z"])
            if ls_res.returncode != 0:
                stderr = ls_res.stderr.decode("utf-8", errors="replace").strip()
                return CheckpointResult(
                    ok=False,
                    active=True,
                    message=f"Falha ao listar arquivos do workspace: {stderr}",
                )

            current_files = [p for p in ls_res.stdout.decode("utf-8").split("\0") if p]
            removed_files = 0
            for rel_path in current_files:
                if rel_path in expected_files or _is_excluded_path(rel_path, self.excluded_dirs):
                    continue
                target = self.repo_root / pathlib.PurePosixPath(rel_path)
                if not target.is_relative_to(self.repo_root):
                    continue
                if target.is_symlink() or target.is_file():
                    target.unlink()
                    removed_files += 1
                    _prune_empty_parents(target, self.repo_root, self.excluded_dirs)

            with tempfile.TemporaryDirectory(prefix="my_harness_rb_") as tmp_dir:
                temp_index = pathlib.Path(tmp_dir) / "index"
                read_res = self._run_git(["read-tree", self.snapshot_tree_sha], index_file=temp_index)
                if read_res.returncode != 0:
                    stderr = read_res.stderr.decode("utf-8", errors="replace").strip()
                    return CheckpointResult(
                        ok=False,
                        active=True,
                        message=f"Falha ao carregar árvore do checkpoint: {stderr}",
                    )

                checkout_res = self._run_git(["checkout-index", "-a", "-f"], index_file=temp_index)
                if checkout_res.returncode != 0:
                    stderr = checkout_res.stderr.decode("utf-8", errors="replace").strip()
                    return CheckpointResult(
                        ok=False,
                        active=True,
                        message=f"Falha ao restaurar arquivos do checkpoint: {stderr}",
                    )

                if self._original_index_bytes is not None:
                    orig_tree = self._original_index_tree
                    if orig_tree is None:
                        orig_index = pathlib.Path(tmp_dir) / "orig_index"
                        orig_index.write_bytes(self._original_index_bytes)
                        wt_res = self._run_git(["write-tree"], index_file=orig_index)
                        if wt_res.returncode != 0:
                            stderr = wt_res.stderr.decode("utf-8", errors="replace").strip()
                            return CheckpointResult(
                                ok=False,
                                active=True,
                                message=f"Falha ao reconstruir índice original: {stderr}",
                            )
                        orig_tree = wt_res.stdout.decode("utf-8").strip()
                        self._original_index_tree = orig_tree

                    restore_idx = self._run_git(["read-tree", orig_tree])
                    if restore_idx.returncode != 0:
                        stderr = restore_idx.stderr.decode("utf-8", errors="replace").strip()
                        return CheckpointResult(
                            ok=False,
                            active=True,
                            message=f"Falha ao restaurar índice Git: {stderr}",
                        )
                elif (self._git_dir / "index").exists():
                    empty_idx = self._run_git(["read-tree", "--empty"])
                    if empty_idx.returncode != 0:
                        stderr = empty_idx.stderr.decode("utf-8", errors="replace").strip()
                        return CheckpointResult(
                            ok=False,
                            active=True,
                            message=f"Falha ao limpar índice Git: {stderr}",
                        )
        except (FileNotFoundError, OSError) as exc:
            return CheckpointResult(
                ok=False,
                active=True,
                message=f"Erro ao executar rollback do workspace: {exc}",
            )

        self.state = CheckpointState.ROLLED_BACK
        restored_files = len(expected_files)
        return CheckpointResult(
            ok=True,
            active=True,
            message=(
                f"Workspace restaurado para o checkpoint {self.snapshot_tree_sha[:8]} "
                f"({restored_files} arquivo(s) restaurado(s), {removed_files} removido(s))."
            ),
            restored_files=restored_files,
            removed_files=removed_files,
        )

    def __enter__(self) -> WorkspaceCheckpoint:
        self.snapshot()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if self.is_active:
            if exc_type is not None:
                self.rollback()
            else:
                self.commit()
        return False


class WorktreeUnavailableError(RuntimeError):
    """Erro lançado quando não é possível criar ou operar um git worktree isolado."""


@dataclass(frozen=True)
class WorktreeResult:
    """Resultado estruturado de validação e aplicação de alterações de um worktree."""

    ok: bool
    path: pathlib.Path | None
    message: str
    patch: str = ""


class SubagentWorktree:
    """Gerenciador de ciclo de vida para workspaces temporários isolados via `git worktree`."""

    def __init__(
        self,
        root_dir: str | pathlib.Path | None = None,
        *,
        base_ref: str = "HEAD",
        worktrees_dir: str | pathlib.Path | None = None,
        prefix: str = "my_harness_wt_",
        excluded_dirs: frozenset[str] = frozenset({".sessions"}),
    ) -> None:
        self._root_dir: pathlib.Path | None = pathlib.Path(root_dir) if root_dir is not None else None
        self.base_ref: str = base_ref
        self._worktrees_dir: pathlib.Path | None = (
            pathlib.Path(worktrees_dir) if worktrees_dir is not None else None
        )
        self._prefix: str = prefix
        self.excluded_dirs: frozenset[str] = _normalize_excluded_dirs(frozenset(excluded_dirs))
        self.repo_root: pathlib.Path | None = None
        self._git_dir: pathlib.Path | None = None
        self.path: pathlib.Path | None = None
        self._base_commit: str | None = None
        self._created: bool = False
        self._cleaned: bool = False

    @property
    def is_active(self) -> bool:
        return self._created and not self._cleaned and self.path is not None and self.path.is_dir()

    def _run_git(
        self,
        args: list[str],
        *,
        cwd: pathlib.Path,
        index_file: pathlib.Path | None = None,
        input_bytes: bytes | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        return _run_git_command(args, cwd=cwd, index_file=index_file, input_bytes=input_bytes)

    def create(self) -> pathlib.Path:
        """Cria um worktree Git desconectado (detached) isolado em diretório temporário."""
        if self.is_active and self.path is not None:
            return self.path

        start_dir = self._root_dir if self._root_dir is not None else pathlib.Path.cwd()
        found = _find_git_repo(start_dir)
        if found is None:
            raise WorktreeUnavailableError(
                f"Diretório não pertence a um repositório Git: {start_dir}"
            )

        repo_root, git_dir = found
        try:
            rev_res = self._run_git(
                ["rev-parse", "--verify", f"{self.base_ref}^{{commit}}"],
                cwd=repo_root,
            )
        except (FileNotFoundError, OSError) as exc:
            raise WorktreeUnavailableError(f"Falha ao executar git em {repo_root}: {exc}") from exc

        if rev_res.returncode != 0:
            stderr = rev_res.stderr.decode("utf-8", errors="replace").strip()
            raise WorktreeUnavailableError(
                f"Referência base inválida para worktree ({self.base_ref!r}): {stderr}"
            )

        base_commit = rev_res.stdout.decode("utf-8", errors="replace").strip()
        if not base_commit:
            raise WorktreeUnavailableError(
                f"Não foi possível resolver o commit base ({self.base_ref!r})."
            )

        parent_dir: pathlib.Path | None = None
        if self._worktrees_dir is not None:
            parent_dir = self._worktrees_dir.resolve()
            parent_dir.mkdir(parents=True, exist_ok=True)

        wt_path = pathlib.Path(
            tempfile.mkdtemp(
                prefix=self._prefix,
                dir=str(parent_dir) if parent_dir is not None else None,
            )
        ).resolve()

        try:
            add_res = self._run_git(
                ["worktree", "add", "--detach", str(wt_path), base_commit],
                cwd=repo_root,
            )
        except (FileNotFoundError, OSError) as exc:
            shutil.rmtree(wt_path, ignore_errors=True)
            raise WorktreeUnavailableError(f"Falha ao criar git worktree: {exc}") from exc

        if add_res.returncode != 0:
            shutil.rmtree(wt_path, ignore_errors=True)
            stderr = add_res.stderr.decode("utf-8", errors="replace").strip()
            raise WorktreeUnavailableError(f"Falha ao criar git worktree em {wt_path}: {stderr}")

        self.repo_root = repo_root
        self._git_dir = git_dir
        self.path = wt_path
        self._base_commit = base_commit
        self._created = True
        self._cleaned = False
        return wt_path

    def diff(self) -> str:
        """Gera patch unificado do worktree (incluindo novos arquivos) sem alterar o índice real."""
        if not self.is_active or self.path is None or self._base_commit is None:
            raise WorktreeUnavailableError("Worktree não está ativo.")

        try:
            with tempfile.TemporaryDirectory(prefix="my_harness_wtdiff_") as tmp_dir:
                temp_index = pathlib.Path(tmp_dir) / "index"
                read_res = self._run_git(
                    ["read-tree", self._base_commit],
                    cwd=self.path,
                    index_file=temp_index,
                )
                if read_res.returncode != 0:
                    stderr = read_res.stderr.decode("utf-8", errors="replace").strip()
                    raise WorktreeUnavailableError(f"Falha ao inicializar índice de diff: {stderr}")

                add_cmd = ["add", "-A", "--", ".", *_build_exclude_pathspecs(self.excluded_dirs)]
                add_res = self._run_git(add_cmd, cwd=self.path, index_file=temp_index)
                if add_res.returncode != 0:
                    stderr = add_res.stderr.decode("utf-8", errors="replace").strip()
                    raise WorktreeUnavailableError(f"Falha ao coletar alterações do worktree: {stderr}")

                diff_res = self._run_git(
                    ["diff", "--cached", "--binary", self._base_commit],
                    cwd=self.path,
                    index_file=temp_index,
                )
                if diff_res.returncode != 0:
                    stderr = diff_res.stderr.decode("utf-8", errors="replace").strip()
                    raise WorktreeUnavailableError(f"Falha ao gerar diff do worktree: {stderr}")

                return diff_res.stdout.decode("utf-8", errors="replace")
        except (FileNotFoundError, OSError) as exc:
            raise WorktreeUnavailableError(f"Erro ao calcular diff do worktree: {exc}") from exc

    def apply_to_parent(self) -> WorktreeResult:
        """Valida com `git apply --check` e aplica o patch do worktree no repositório pai."""
        if not self.is_active or self.repo_root is None:
            return WorktreeResult(
                ok=False,
                path=self.path,
                message="Worktree não está ativo.",
                patch="",
            )

        patch = self.diff()
        if not patch.strip():
            return WorktreeResult(
                ok=True,
                path=self.path,
                message="Nenhuma alteração no worktree para aplicar.",
                patch="",
            )

        patch_bytes = patch.encode("utf-8")
        try:
            check_res = self._run_git(
                ["apply", "--check", "--whitespace=nowarn", "-"],
                cwd=self.repo_root,
                input_bytes=patch_bytes,
            )
            if check_res.returncode != 0:
                stderr = check_res.stderr.decode("utf-8", errors="replace").strip()
                return WorktreeResult(
                    ok=False,
                    path=self.path,
                    message=f"Falha na validação do patch no repositório pai: {stderr}",
                    patch=patch,
                )

            apply_res = self._run_git(
                ["apply", "--whitespace=nowarn", "-"],
                cwd=self.repo_root,
                input_bytes=patch_bytes,
            )
            if apply_res.returncode != 0:
                stderr = apply_res.stderr.decode("utf-8", errors="replace").strip()
                return WorktreeResult(
                    ok=False,
                    path=self.path,
                    message=f"Falha ao aplicar patch no repositório pai: {stderr}",
                    patch=patch,
                )
        except (FileNotFoundError, OSError) as exc:
            return WorktreeResult(
                ok=False,
                path=self.path,
                message=f"Erro ao aplicar patch no repositório pai: {exc}",
                patch=patch,
            )

        return WorktreeResult(
            ok=True,
            path=self.path,
            message=f"Alterações do worktree aplicadas com sucesso em {self.repo_root}.",
            patch=patch,
        )

    def cleanup(self) -> None:
        """Remove o worktree e limpa metadados do Git de forma idempotente."""
        removed_cleanly = False
        if self.repo_root is not None and self.path is not None:
            try:
                remove_res = self._run_git(
                    ["worktree", "remove", "--force", str(self.path)],
                    cwd=self.repo_root,
                )
                if remove_res.returncode == 0 and not self.path.exists():
                    removed_cleanly = True
            except (FileNotFoundError, OSError):
                pass

        if self.path is not None and self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)

        if self.repo_root is not None and not removed_cleanly:
            try:
                self._run_git(["worktree", "prune"], cwd=self.repo_root)
            except (FileNotFoundError, OSError):
                pass

        self._cleaned = True
        self._created = False

    def __enter__(self) -> SubagentWorktree:
        self.create()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        self.cleanup()
        return False

    async def __aenter__(self) -> SubagentWorktree:
        await asyncio.to_thread(self.create)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        try:
            await asyncio.to_thread(self.cleanup)
        except BaseException:
            self.cleanup()
            raise
        return False
