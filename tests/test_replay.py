from __future__ import annotations

import asyncio
import json
import pathlib
import tempfile
import unittest

from agent import Agent
from guardrails import PathSandboxingGuardrail
from providers import ReplayDivergenceError, ReplayProvider
from scripts.export_replay_fixture import export_fixture


FIXTURE_PATH = pathlib.Path(__file__).resolve().parent / "fixtures" / "sample_tool_session.json"


class TestReplayProvider(unittest.TestCase):
    def test_replay_executes_tool_chain_offline_from_fixture(self) -> None:
        provider = ReplayProvider(FIXTURE_PATH)
        self.assertEqual(provider.turn_index, 0)
        self.assertEqual(provider.remaining_turns, 3)

        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td)
            agent = Agent(
                model=provider,
                instructions="Você é um agente de teste offline.",
                workspace_dir=ws,
                checkpointing=False,
                auto_approve=True,
            )
            result = asyncio.run(agent.run("Crie notes.txt e confirme o conteúdo."))

            self.assertEqual(result, "Arquivo notes.txt criado e validado.")
            self.assertEqual(agent.n_turns, 3)
            self.assertAlmostEqual(agent.cost, 0.0003)
            self.assertEqual(provider.turn_index, 3)
            self.assertEqual(provider.remaining_turns, 0)
            self.assertEqual((ws / "notes.txt").read_text(encoding="utf-8"), "offline replay ok\n")

    def test_divergence_raises_error_with_exact_message_index(self) -> None:
        provider = ReplayProvider(FIXTURE_PATH)
        with tempfile.TemporaryDirectory() as td:
            agent = Agent(
                model=provider,
                instructions="Você é um agente de teste offline.",
                workspace_dir=td,
                checkpointing=False,
                auto_approve=True,
            )
            with self.assertRaises(ReplayDivergenceError) as ctx:
                asyncio.run(agent.run("Prompt diferente do gravado."))

        self.assertEqual(ctx.exception.turn_index, 0)
        self.assertEqual(ctx.exception.message_index, 1)

        provider.reset()
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td)
            (ws / "notes.txt").write_text("outro conteudo", encoding="utf-8")

            async def divergent_read(path: str) -> str:
                del path
                return "   1: conteudo adulterado"

            with self.assertRaises(ReplayDivergenceError) as tool_ctx:
                bad_agent = Agent(
                    model=provider,
                    instructions="Você é um agente de teste offline.",
                    workspace_dir=ws,
                    checkpointing=False,
                    auto_approve=True,
                )
                bad_agent.tools["read_file"] = divergent_read  # type: ignore[index]
                asyncio.run(bad_agent.run("Crie notes.txt e confirme o conteúdo."))

        self.assertEqual(tool_ctx.exception.turn_index, 2)
        self.assertEqual(tool_ctx.exception.message_index, 5)

        exhausted_provider = ReplayProvider(
            {
                "messages": [
                    {"role": "user", "content": "oi"},
                    {"role": "assistant", "content": "olá", "tool_calls": [], "cost": 0.0},
                ]
            }
        )
        asyncio.run(exhausted_provider.complete([{"role": "user", "content": "oi"}], []))
        with self.assertRaises(ReplayDivergenceError) as exh_ctx:
            asyncio.run(exhausted_provider.complete([{"role": "user", "content": "mais"}], []))
        self.assertEqual(exh_ctx.exception.turn_index, 1)

    def test_ignore_system_message_allows_dynamic_system_prompt(self) -> None:
        provider = ReplayProvider(FIXTURE_PATH, ignore_system_message=True)
        with tempfile.TemporaryDirectory() as td:
            agent = Agent(
                model=provider,
                instructions="Instrução dinâmica completamente diferente.",
                workspace_dir=td,
                checkpointing=False,
                auto_approve=True,
            )
            result = asyncio.run(agent.run("Crie notes.txt e confirme o conteúdo."))
            self.assertEqual(result, "Arquivo notes.txt criado e validado.")

        provider.reset()
        with tempfile.TemporaryDirectory() as td:
            agent = Agent(
                model=provider,
                instructions="Instrução dinâmica completamente diferente.",
                workspace_dir=td,
                checkpointing=False,
                auto_approve=True,
            )
            with self.assertRaises(ReplayDivergenceError) as ctx:
                asyncio.run(agent.run("Outro prompt de usuário."))
            self.assertEqual(ctx.exception.message_index, 1)

    def test_guardrail_block_replayed_offline(self) -> None:
        session_payload = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Leia .env"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c_env", "name": "read_file", "args": {"path": ".env"}}],
                    "cost": 0.0001,
                },
                {
                    "role": "tool",
                    "tool_call_id": "c_env",
                    "name": "read_file",
                    "content": "Blocked by path sandbox (sensitive path).",
                },
                {
                    "role": "assistant",
                    "content": "Acesso ao arquivo .env foi bloqueado pelo sandbox.",
                    "tool_calls": [],
                    "cost": 0.0001,
                },
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td)
            (ws / ".env").write_text("SECRET=123\n", encoding="utf-8")
            provider = ReplayProvider(session_payload)
            agent = Agent(
                model=provider,
                instructions="sys",
                workspace_dir=ws,
                guardrails=[PathSandboxingGuardrail(root_dir=ws)],
                checkpointing=False,
                auto_approve=True,
            )
            out = asyncio.run(agent.run("Leia .env"))
            self.assertEqual(out, "Acesso ao arquivo .env foi bloqueado pelo sandbox.")
            self.assertEqual(agent.n_turns, 2)

    def test_compaction_trigger_replayed_offline(self) -> None:
        base_messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
        ]
        summary_prompt = {
            "role": "user",
            "content": "Resuma a conversa. Preserve decisões tomadas e questões não resolvidas.",
        }
        compacted_messages = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "Resumo compacto."},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
        ]
        provider = ReplayProvider(
            {
                "turns": [
                    {
                        "expected_messages": base_messages + [summary_prompt],
                        "response": {"content": "Resumo compacto.", "tool_calls": [], "cost": 0.0001},
                    },
                    {
                        "expected_messages": compacted_messages,
                        "response": {"content": "Resposta pós-compactação.", "tool_calls": [], "cost": 0.0001},
                    },
                ]
            }
        )
        agent = Agent(
            model=provider,
            instructions="sys",
            messages=base_messages[:-1],
            compact_at_tokens=10,
            checkpointing=False,
        )
        reply = asyncio.run(agent.run("u4"))
        self.assertEqual(reply, "Resposta pós-compactação.")
        self.assertEqual(len(agent.messages), 7)
        self.assertEqual(agent.messages[1]["content"], "Resumo compacto.")

    def test_export_replay_fixture_redacts_secrets_and_roundtrips(self) -> None:
        raw_session = {
            "session_id": "raw_demo",
            "n_turns": 2,
            "cost": 0.0002,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Verifique a chave"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "name": "read_file", "args": {"path": "key.txt"}}],
                    "cost": 0.0001,
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "name": "read_file",
                    "content": "token=sk-test-1234567890abcdef123456",
                },
                {
                    "role": "assistant",
                    "content": "Chave lida com segurança.",
                    "tool_calls": [],
                    "cost": 0.0001,
                },
            ],
            "history": [],
        }
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "raw.json"
            dst = pathlib.Path(td) / "fixtures" / "sanitized.json"
            src.write_text(json.dumps(raw_session, ensure_ascii=False), encoding="utf-8")

            export_fixture(src, dst)
            exported_text = dst.read_text(encoding="utf-8")
            self.assertNotIn("sk-test-1234567890abcdef123456", exported_text)
            self.assertIn("[REDACTED]", exported_text)

            reloaded = ReplayProvider(dst)
            self.assertEqual(reloaded.remaining_turns, 2)


if __name__ == "__main__":
    unittest.main()
