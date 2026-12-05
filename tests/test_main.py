from __future__ import annotations

import asyncio
import contextlib
import io
import pathlib
import tempfile
import threading
import time
import unittest
from unittest import mock

from agent import AgentEvent, ApprovalAction, EventType
import main
from session import save_session_file


class TestMultiAgentTerminalStreamRenderer(unittest.TestCase):
    def test_single_agent_output_with_agent_name_preserves_legacy_format(self) -> None:
        buf = io.StringIO()
        renderer = main.TerminalStreamRenderer(stream=buf)

        events = [
            AgentEvent(type=EventType.TOKEN, text="Olá", agent_name="SWE-Agent"),
            AgentEvent(
                type=EventType.TOOL_START,
                tool_name="read_file",
                tool_args={"path": "a.py"},
                tool_call_id="1",
                agent_name="SWE-Agent",
            ),
            AgentEvent(
                type=EventType.TOOL_END,
                tool_name="read_file",
                tool_output="ok",
                tool_call_id="1",
                agent_name="SWE-Agent",
            ),
            AgentEvent(type=EventType.FINAL, text="Olá", agent_name="SWE-Agent"),
        ]
        for ev in events:
            renderer.handle(ev)

        output = buf.getvalue()
        self.assertNotIn("[SWE-Agent]", output)
        self.assertIn("\nAgente: Olá\n", output)
        self.assertIn("\n[Executando ferramenta]: read_file (a.py)\n", output)
        self.assertIn("[Ferramenta concluída]: read_file -> ok\n", output)

    def test_multi_agent_interleaved_events_attribute_speakers_cleanly(self) -> None:
        buf = io.StringIO()
        renderer = main.TerminalStreamRenderer(stream=buf)

        events = [
            AgentEvent(type=EventType.TOKEN, text="Oi", agent_name="pai"),
            AgentEvent(type=EventType.TOKEN, text="!", agent_name="pai"),
            AgentEvent(type=EventType.TOKEN, text="Fazendo", agent_name="worker-1"),
            AgentEvent(
                type=EventType.TOOL_START,
                tool_name="write_file",
                tool_args={"path": "b.py"},
                tool_call_id="t1",
                agent_name="worker-1",
            ),
            AgentEvent(
                type=EventType.TOOL_END,
                tool_name="write_file",
                tool_output="escreveu 10 bytes",
                tool_call_id="t1",
                agent_name="worker-1",
            ),
            AgentEvent(type=EventType.TOKEN, text="Pronto", agent_name="pai"),
            AgentEvent(type=EventType.FINAL, text="Pronto", agent_name="pai"),
        ]
        for ev in events:
            renderer.handle(ev)

        output = buf.getvalue()
        self.assertIn("\n[worker-1]: Fazendo\n", output)
        self.assertIn("\n[worker-1] [Executando ferramenta]: write_file (b.py)\n", output)
        self.assertIn("[worker-1] [Ferramenta concluída]: write_file -> escreveu 10 bytes\n", output)
        self.assertIn("\n[pai]: Pronto\n", output)

    def test_show_agent_name_flag_prefixes_even_single_agent(self) -> None:
        buf = io.StringIO()
        renderer = main.TerminalStreamRenderer(stream=buf, show_agent_name=True)

        renderer.handle(AgentEvent(type=EventType.FINAL, text="Feito.", agent_name="solo"))
        self.assertEqual(buf.getvalue(), "\n[solo]: Feito.\n")


class TestSerializedApprovalPrompt(unittest.TestCase):
    def test_concurrent_prompts_serialize_strictly_with_asyncio_lock(self) -> None:
        prompts_seen: list[str] = []
        active_inputs = 0
        max_concurrent_inputs = 0
        state_guard = threading.Lock()
        answers = iter(["s", "n"])

        def blocking_input(prompt: str) -> str:
            nonlocal active_inputs, max_concurrent_inputs
            with state_guard:
                active_inputs += 1
                max_concurrent_inputs = max(max_concurrent_inputs, active_inputs)
                prompts_seen.append(prompt)
                reply = next(answers)
            time.sleep(0.05)
            with state_guard:
                active_inputs -= 1
            return reply

        async def run_concurrent() -> tuple[object, object]:
            lock = asyncio.Lock()
            parent_cb = main.create_approval_prompt(lock=lock)
            child_cb = parent_cb.for_agent("worker-1")
            with mock.patch("builtins.input", side_effect=blocking_input):
                return await asyncio.gather(
                    parent_cb("bash", {"cmd": "echo 1"}),
                    child_cb("write_file", {"path": "x.txt", "content": "abc"}),
                )

        dec_parent, dec_child = asyncio.run(run_concurrent())
        self.assertEqual(max_concurrent_inputs, 1)
        self.assertEqual(len(prompts_seen), 2)
        self.assertIn("\n[Aprovação] ", prompts_seen[0])
        self.assertIn("\n[Aprovação][worker-1] ", prompts_seen[1])
        self.assertEqual(dec_parent.action, ApprovalAction.APPROVE)
        self.assertEqual(dec_child.action, ApprovalAction.REJECT)

    def test_terminal_chat_wires_lock_backed_approval_prompt_to_agent(self) -> None:
        captured: list[object] = []
        original_agent = main.Agent

        class _FakeProvider:
            model = "fake"

        def capture_agent(*args: object, **kwargs: object) -> object:
            inst = original_agent(*args, **kwargs)
            captured.append(inst)
            return inst

        out = io.StringIO()
        with (
            mock.patch("main.get_provider", return_value=_FakeProvider()),
            mock.patch("main.Agent", side_effect=capture_agent),
            mock.patch("builtins.input", side_effect=["exit"]),
            contextlib.redirect_stdout(out),
        ):
            asyncio.run(main.terminal_chat())

        self.assertEqual(len(captured), 1)
        cb = getattr(captured[0], "approval_callback")
        self.assertTrue(callable(getattr(cb, "for_agent", None)))
        self.assertTrue(isinstance(getattr(cb, "lock", None), asyncio.Lock))


class TestResumeReplCommand(unittest.TestCase):
    def test_resume_defaults_to_last_and_keeps_load_command_working(self) -> None:
        class _NoCallProvider:
            model = "fake"

            async def complete(self, messages: object, tools: object) -> object:
                del messages, tools
                raise AssertionError("Model provider should not be called by /resume or /load")

        with tempfile.TemporaryDirectory() as td:
            sessions_dir = pathlib.Path(td) / "sessions"
            save_session_file(
                sessions_dir / "s_older.json",
                n_turns=1,
                cost=0.01,
                messages=[{"role": "user", "content": "old"}],
                metadata={
                    "session_id": "s_older",
                    "started_at": "2026-12-01T10:00:00",
                    "updated_at": "2026-12-01T10:00:00",
                    "history": [{"speaker": "user", "text": "old", "timestamp": "2026-12-01T10:00:00"}],
                },
            )
            save_session_file(
                sessions_dir / "s_newer.json",
                n_turns=2,
                cost=0.02,
                messages=[{"role": "user", "content": "new"}],
                metadata={
                    "session_id": "s_newer",
                    "started_at": "2026-12-02T10:00:00",
                    "updated_at": "2026-12-02T10:00:00",
                    "history": [{"speaker": "user", "text": "new", "timestamp": "2026-12-02T10:00:00"}],
                },
            )

            out = io.StringIO()
            with (
                mock.patch("main.get_provider", return_value=_NoCallProvider()),
                mock.patch("builtins.input", side_effect=["/resume", "/load s_older", "/resume s_newer", "exit"]),
                contextlib.redirect_stdout(out),
            ):
                result = asyncio.run(main.terminal_chat(sessions_dir=sessions_dir, workspace_dir=td))

        rendered = out.getvalue()
        self.assertEqual(result["session_id"], "s_newer")
        self.assertIn("[Sessão carregada]: s_newer", rendered)
        self.assertIn("[Sessão carregada]: s_older", rendered)


if __name__ == "__main__":
    unittest.main()
