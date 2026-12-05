#!/usr/bin/env python3
"""Utilitário para sanitizar sessões JSON em fixtures determinísticas de replay."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from guardrails.secrets_redaction import SecretsRedactionGuardrail  # noqa: E402
from session import load_session_file  # noqa: E402


def sanitize_value(value: Any, guardrail: SecretsRedactionGuardrail) -> Any:
    """Aplica redação de segredos recursivamente em strings, listas e dicionários."""
    if isinstance(value, str):
        return guardrail.sanitize_output("replay_export", value)
    if isinstance(value, list):
        return [sanitize_value(item, guardrail) for item in value]
    if isinstance(value, dict):
        return {k: sanitize_value(v, guardrail) for k, v in value.items()}
    return value


def sanitize_session_payload(
    data: dict[str, Any],
    guardrail: SecretsRedactionGuardrail | None = None,
) -> dict[str, Any]:
    """Sanitiza mensagens, histórico e metadados de uma sessão antes de gravar como fixture."""
    active_guardrail = guardrail if guardrail is not None else SecretsRedactionGuardrail()
    return sanitize_value(data, active_guardrail)


def export_fixture(
    source_path: str | pathlib.Path,
    output_path: str | pathlib.Path,
) -> pathlib.Path:
    """Lê uma sessão JSON, remove segredos e grava a fixture sanitizada no destino."""
    data, _messages, _n_turns, _cost = load_session_file(source_path)
    sanitized = sanitize_session_payload(data)
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(sanitized, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exporta uma sessão salva como fixture sanitizada de replay.")
    parser.add_argument("source", help="Caminho do arquivo JSON de sessão de origem.")
    parser.add_argument("output", help="Caminho do arquivo JSON de fixture de destino.")
    args = parser.parse_args(argv)
    written = export_fixture(args.source, args.output)
    print(f"Fixture sanitizada gravada em: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
