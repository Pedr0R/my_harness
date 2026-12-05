from __future__ import annotations

import os
import pathlib
from dotenv import load_dotenv


_ENV_LOADED_ONCE = False


def _detect_editable_repo_env() -> pathlib.Path | None:
    """Retorna o .env da raiz do repositório apenas em instalações editáveis/locais."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    if (repo_root / "pyproject.toml").is_file() and (repo_root / ".env").is_file():
        return repo_root / ".env"
    return None


def load_runtime_env(
    env_file: str | pathlib.Path | None = None,
    *,
    home_dir: pathlib.Path | None = None,
    repo_root: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    """Carrega arquivos .env na precedência determinística sem ler o workspace alvo."""
    global _ENV_LOADED_ONCE

    candidates: list[pathlib.Path] = []
    explicit = env_file if env_file is not None else os.getenv("MYHNS_ENV_FILE")
    if explicit is not None and str(explicit).strip():
        explicit_path = pathlib.Path(explicit).expanduser().resolve()
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Arquivo de ambiente não encontrado: {explicit_path}")
        candidates.append(explicit_path)

    active_home: pathlib.Path | None = None
    if home_dir is not None:
        active_home = home_dir.expanduser().resolve()
    else:
        try:
            active_home = pathlib.Path.home().resolve()
        except RuntimeError:
            active_home = None

    if active_home is not None:
        global_env = active_home / ".myhns" / ".env"
        if global_env.is_file():
            candidates.append(global_env)

    if repo_root is not None:
        explicit_repo_env = pathlib.Path(repo_root).resolve() / ".env"
        if explicit_repo_env.is_file():
            candidates.append(explicit_repo_env)
    else:
        editable_env = _detect_editable_repo_env()
        if editable_env is not None:
            candidates.append(editable_env)

    loaded: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        load_dotenv(dotenv_path=resolved, override=False)
        loaded.append(resolved)

    _ENV_LOADED_ONCE = True
    return loaded


def ensure_runtime_env_loaded() -> list[pathlib.Path]:
    """Carrega o ambiente padrão uma única vez por processo para chamadas implícitas."""
    if _ENV_LOADED_ONCE:
        return []
    return load_runtime_env()


def reset_runtime_env_state() -> None:
    """Reinicia o estado interno de carregamento de ambiente para uso em testes."""
    global _ENV_LOADED_ONCE
    _ENV_LOADED_ONCE = False
