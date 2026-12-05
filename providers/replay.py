from __future__ import annotations

from dataclasses import dataclass
import json
import pathlib
from typing import Any

from providers.base import ModelResponse, ToolCall


class ReplayDivergenceError(RuntimeError):
    """Exceção levantada quando o histórico recebido diverge da sessão gravada."""

    def __init__(
        self,
        message: str,
        *,
        turn_index: int,
        message_index: int,
        expected: dict[str, Any] | None = None,
        actual: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.turn_index = turn_index
        self.message_index = message_index
        self.expected = expected
        self.actual = actual


def _normalize_tool_call(tc: Any) -> dict[str, Any]:
    if isinstance(tc, dict):
        tc_id = str(tc.get("id") or "")
        name = str(tc.get("name") or "")
        raw_args = tc.get("args")
    else:
        tc_id = str(getattr(tc, "id", "") or "")
        name = str(getattr(tc, "name", "") or "")
        raw_args = getattr(tc, "args", None)
    args = dict(raw_args) if isinstance(raw_args, dict) else {}
    return {"id": tc_id, "name": name, "args": args}


def _normalize_message(msg: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        "role": str(msg.get("role") or ""),
        "content": "" if msg.get("content") is None else str(msg.get("content")),
    }
    if msg.get("name") is not None:
        normalized["name"] = str(msg["name"])
    if msg.get("tool_call_id") is not None:
        normalized["tool_call_id"] = str(msg["tool_call_id"])
    raw_calls = msg.get("tool_calls")
    if raw_calls:
        normalized["tool_calls"] = [_normalize_tool_call(tc) for tc in raw_calls]
    return normalized


def _response_from_dict(entry: dict[str, Any]) -> ModelResponse:
    raw_calls = entry.get("tool_calls") or []
    tool_calls: list[ToolCall] = []
    for tc in raw_calls:
        norm = _normalize_tool_call(tc)
        tool_calls.append(ToolCall(id=norm["id"], name=norm["name"], args=norm["args"]))
    return ModelResponse(
        content="" if entry.get("content") is None else str(entry.get("content")),
        tool_calls=tool_calls,
        cost=float(entry.get("cost") or 0.0),
        role=str(entry.get("role") or "assistant"),
        raw_content=entry.get("raw_content"),
    )


@dataclass(frozen=True)
class _RecordedTurn:
    expected_messages: list[dict[str, Any]]
    response: ModelResponse


class ReplayProvider:
    """Provedor determinístico offline que reproduz respostas gravadas em sessões JSON."""

    def __init__(
        self,
        source: dict[str, Any] | str | pathlib.Path,
        *,
        strict_history: bool = True,
        ignore_system_message: bool = False,
    ) -> None:
        data = self._load_source(source)
        self.model = "replay"
        self._strict_history = strict_history
        self._ignore_system_message = ignore_system_message
        self._turns = self._parse_turns(data)
        self._cursor = 0

    @staticmethod
    def _load_source(source: dict[str, Any] | str | pathlib.Path) -> dict[str, Any]:
        if isinstance(source, dict):
            return source
        path = pathlib.Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Fixture de replay não encontrada: {path}")
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Fixture de replay com JSON inválido ({path}): {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"Formato de fixture inválido em {path}: esperado objeto JSON.")
        return loaded

    @staticmethod
    def _parse_turns(data: dict[str, Any]) -> list[_RecordedTurn]:
        turns: list[_RecordedTurn] = []
        raw_turns = data.get("turns")
        if isinstance(raw_turns, list):
            for entry in raw_turns:
                if not isinstance(entry, dict):
                    raise ValueError("Cada item de 'turns' deve ser um objeto JSON.")
                expected = [
                    _normalize_message(m)
                    for m in (entry.get("expected_messages") or [])
                    if isinstance(m, dict)
                ]
                resp_entry = entry.get("response")
                if not isinstance(resp_entry, dict):
                    raise ValueError("Cada turno de replay exige um objeto 'response'.")
                turns.append(_RecordedTurn(expected_messages=expected, response=_response_from_dict(resp_entry)))
        else:
            raw_messages = data.get("messages")
            if not isinstance(raw_messages, list):
                raise ValueError("Fonte de replay inválida: esperado 'turns' ou 'messages'.")
            for idx, msg in enumerate(raw_messages):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    prefix = [
                        _normalize_message(m)
                        for m in raw_messages[:idx]
                        if isinstance(m, dict)
                    ]
                    turns.append(_RecordedTurn(expected_messages=prefix, response=_response_from_dict(msg)))

        if not turns:
            raise ValueError("Nenhum turno 'assistant' encontrado na fonte de replay.")
        return turns

    @property
    def turn_index(self) -> int:
        return self._cursor

    @property
    def remaining_turns(self) -> int:
        return len(self._turns) - self._cursor

    def reset(self) -> None:
        self._cursor = 0

    def _validate_history(
        self,
        turn_index: int,
        expected: list[dict[str, Any]],
        actual_raw: list[dict[str, Any]],
    ) -> None:
        actual = [_normalize_message(m) for m in actual_raw]
        limit = min(len(expected), len(actual))
        for idx in range(limit):
            if (
                self._ignore_system_message
                and idx == 0
                and expected[0].get("role") == "system"
                and actual[0].get("role") == "system"
            ):
                continue
            if expected[idx] != actual[idx]:
                raise ReplayDivergenceError(
                    f"Histórico divergente no turno {turn_index}, mensagem {idx}.",
                    turn_index=turn_index,
                    message_index=idx,
                    expected=expected[idx],
                    actual=actual[idx],
                )

        if len(expected) != len(actual):
            mismatch_idx = limit
            exp_msg = expected[mismatch_idx] if mismatch_idx < len(expected) else None
            act_msg = actual[mismatch_idx] if mismatch_idx < len(actual) else None
            raise ReplayDivergenceError(
                f"Quantidade de mensagens divergente no turno {turn_index}, índice {mismatch_idx} "
                f"(esperado {len(expected)}, recebido {len(actual)}).",
                turn_index=turn_index,
                message_index=mismatch_idx,
                expected=exp_msg,
                actual=act_msg,
            )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        del tools
        if self._cursor >= len(self._turns):
            last_msg = _normalize_message(messages[-1]) if messages else None
            raise ReplayDivergenceError(
                f"Turnos de replay esgotados no turno {self._cursor}.",
                turn_index=self._cursor,
                message_index=len(messages),
                expected=None,
                actual=last_msg,
            )

        turn = self._turns[self._cursor]
        if self._strict_history:
            self._validate_history(self._cursor, turn.expected_messages, messages)

        self._cursor += 1
        rec = turn.response
        return ModelResponse(
            content=rec.content,
            tool_calls=[ToolCall(id=tc.id, name=tc.name, args=dict(tc.args)) for tc in rec.tool_calls],
            cost=rec.cost,
            role=rec.role,
            raw_content=rec.raw_content,
        )
