from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
import pathlib

from guardrails.base import BaseGuardrail
from guardrails.command_safety import CommandSafetyGuardrail
from guardrails.loop_detection import LoopDetectionGuardrail
from guardrails.path_sandbox import PathSandboxingGuardrail
from guardrails.secrets_redaction import SecretsRedactionGuardrail


GUARDRAIL_NAMES: tuple[str, ...] = (
    "path_sandboxing",
    "command_safety",
    "secrets_redaction",
    "loop_detection",
)
GUARDRAIL_CHOICES: tuple[str, ...] = (*GUARDRAIL_NAMES, "all")

_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off", "n"})
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on", "y"})


def _parse_bool_env(env_name: str, default: bool = True) -> bool:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _FALSY_ENV_VALUES:
        return False
    if normalized in _TRUTHY_ENV_VALUES:
        return True
    raise ValueError(
        f"Valor booleano inválido em {env_name}={raw!r}. Use true/false ou 1/0."
    )


@dataclass
class GuardrailsConfig:
    path_sandboxing: bool = True
    command_safety: bool = True
    secrets_redaction: bool = True
    loop_detection: bool = True
    root_dir: pathlib.Path | None = None
    loop_max_repeats: int = 3

    @classmethod
    def from_env(cls) -> GuardrailsConfig:
        return cls(
            path_sandboxing=_parse_bool_env("GUARDRAIL_PATH_SANDBOXING", default=True),
            command_safety=_parse_bool_env("GUARDRAIL_COMMAND_SAFETY", default=True),
            secrets_redaction=_parse_bool_env("GUARDRAIL_SECRETS_REDACTION", default=True),
            loop_detection=_parse_bool_env("GUARDRAIL_LOOP_DETECTION", default=True),
        )

    @classmethod
    def from_env_with_disabled(
        cls,
        disabled_guardrails: Sequence[str] | None = None,
        *,
        root_dir: str | pathlib.Path | None = None,
    ) -> GuardrailsConfig:
        """Carrega configuração do ambiente, aplica root_dir e valida flags de desabilitação."""
        disabled = tuple(disabled_guardrails or ())
        unknown = [name for name in disabled if name not in GUARDRAIL_CHOICES]
        if unknown:
            valid = ", ".join(GUARDRAIL_CHOICES)
            raise ValueError(
                f"Guardrail desconhecido: {', '.join(repr(u) for u in unknown)}. Opções: {valid}."
            )

        config = cls.from_env()
        if root_dir is not None:
            config.root_dir = pathlib.Path(root_dir).resolve()

        disabled_set = set(disabled)
        if "all" in disabled_set:
            for name in GUARDRAIL_NAMES:
                setattr(config, name, False)
        else:
            for name in disabled_set:
                setattr(config, name, False)
        return config


def build_guardrails(config: GuardrailsConfig | None = None) -> list[BaseGuardrail]:
    cfg = config if config is not None else GuardrailsConfig()
    guardrails: list[BaseGuardrail] = []
    if cfg.path_sandboxing:
        guardrails.append(PathSandboxingGuardrail(root_dir=cfg.root_dir))
    if cfg.command_safety:
        guardrails.append(CommandSafetyGuardrail())
    if cfg.secrets_redaction:
        guardrails.append(SecretsRedactionGuardrail())
    if cfg.loop_detection:
        guardrails.append(LoopDetectionGuardrail(max_repeats=cfg.loop_max_repeats))
    return guardrails
