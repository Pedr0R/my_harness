from __future__ import annotations

from tools.common import ToolSpec


async def tool_spawn_subagent(
    task: str,
    name: str = "subagent",
    instructions: str | None = None,
    isolated: bool = False,
    apply_changes: bool = False,
    max_turns: int = 15,
    max_cost: float | None = None,
) -> str:
    """Handler padrão da ferramenta nativa `spawn_subagent` quando chamada sem Agent pai."""
    del task, name, instructions, isolated, apply_changes, max_turns, max_cost
    return "ERRO: spawn_subagent requer um Agent pai vinculado."


SPAWN_SUBAGENT_SPEC = ToolSpec(
    name="spawn_subagent",
    description=(
        "Delega uma tarefa focada para um subagente isolado com orçamento compartilhado, "
        "guardrails clonados e isolamento opcional via git worktree."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Descrição clara da tarefa a ser executada pelo subagente.",
            },
            "name": {
                "type": "string",
                "description": "Nome identificador do subagente (padrão: 'subagent').",
            },
            "instructions": {
                "type": "string",
                "description": "Instruções de sistema opcionais específicas para o subagente.",
            },
            "isolated": {
                "type": "boolean",
                "description": "Se true, executa o subagente em um git worktree temporário isolado.",
            },
            "apply_changes": {
                "type": "boolean",
                "description": "Se true e isolated=true, aplica as alterações validadas ao repositório pai.",
            },
            "max_turns": {
                "type": "integer",
                "description": "Limite máximo de turnos do subagente (padrão: 15).",
            },
            "max_cost": {
                "type": "number",
                "description": "Teto opcional de custo para o subagente dentro do saldo restante do pai.",
            },
        },
        "required": ["task"],
    },
    handler=tool_spawn_subagent,
    checks_path=False,
    requires_approval=False,
)
