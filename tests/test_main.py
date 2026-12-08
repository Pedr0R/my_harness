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
import guardrails
import headless
import main
import permissions
from providers.base import ModelResponse
from session import save_session_file
import ui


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
            with mock.patch(
                "builtins.input",
                side_effect=["/resume", "/load s_older", "/resume s_newer", "exit"],
            ):
                result = asyncio.run(
                    main.terminal_chat(
                        sessions_dir=sessions_dir,
                        workspace_dir=td,
                        provider=_NoCallProvider(),
                        stdout=out,
                    )
                )

        rendered = out.getvalue()
        self.assertEqual(result["session_id"], "s_newer")
        self.assertIn("[Sessão carregada]: s_newer", rendered)
        self.assertIn("[Sessão carregada]: s_older", rendered)


class TestRuntimeBootstrapAndParity(unittest.TestCase):
    def test_interactive_resume_applies_relative_turn_and_cost_budgets(self) -> None:
        class _SequenceProvider:
            model = "fake-seq"

            def __init__(self, responses: list[ModelResponse]) -> None:
                self._responses = list(responses)
                self.calls = 0

            async def complete(
                self,
                messages: list[dict[str, object]],
                tools: list[dict[str, object]],
            ) -> ModelResponse:
                del messages, tools
                self.calls += 1
                return self._responses.pop(0)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"
            save_session_file(
                sessions_dir / "s_resumed.json",
                n_turns=5,
                cost=0.50,
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "old"}],
                metadata={
                    "session_id": "s_resumed",
                    "started_at": "2026-12-01T10:00:00",
                    "updated_at": "2026-12-01T10:00:00",
                    "history": [{"speaker": "user", "text": "old", "timestamp": "2026-12-01T10:00:00"}],
                },
            )

            provider = _SequenceProvider(
                [
                    ModelResponse(content="turno_1_ok", cost=0.10),
                    ModelResponse(content="turno_2_ok", cost=0.15),
                ]
            )
            out = io.StringIO()
            with mock.patch("builtins.input", side_effect=["primeiro", "segundo", "terceiro", "exit"]):
                result = asyncio.run(
                    main.terminal_chat(
                        session_id="s_resumed",
                        sessions_dir=sessions_dir,
                        workspace_dir=root,
                        max_turns=2,
                        max_cost=0.30,
                        streaming=False,
                        provider=provider,
                        stdout=out,
                    )
                )

        rendered = out.getvalue()
        self.assertEqual(provider.calls, 2)
        self.assertIn("Agente: turno_1_ok", rendered)
        self.assertIn("Agente: turno_2_ok", rendered)
        self.assertIn("[Limite atingido]:", rendered)
        self.assertEqual(result["raw_agent_memory"]["turns"], 7)

    def test_interactive_mid_repl_load_and_resume_recalculate_relative_budgets(self) -> None:
        class _CountingProvider:
            model = "fake-counting"

            def __init__(self) -> None:
                self.calls = 0

            async def complete(
                self,
                messages: list[dict[str, object]],
                tools: list[dict[str, object]],
            ) -> ModelResponse:
                del messages, tools
                self.calls += 1
                return ModelResponse(content=f"ok_{self.calls}", cost=0.05)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"
            save_session_file(
                sessions_dir / "s_five.json",
                n_turns=5,
                cost=0.40,
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "five"}],
                metadata={
                    "session_id": "s_five",
                    "started_at": "2026-12-01T10:00:00",
                    "updated_at": "2026-12-01T10:00:00",
                    "history": [{"speaker": "user", "text": "five", "timestamp": "2026-12-01T10:00:00"}],
                },
            )
            save_session_file(
                sessions_dir / "s_ten.json",
                n_turns=10,
                cost=1.00,
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "ten"}],
                metadata={
                    "session_id": "s_ten",
                    "started_at": "2026-12-02T10:00:00",
                    "updated_at": "2026-12-02T10:00:00",
                    "history": [{"speaker": "user", "text": "ten", "timestamp": "2026-12-02T10:00:00"}],
                },
            )

            provider = _CountingProvider()
            out = io.StringIO()
            with mock.patch(
                "builtins.input",
                side_effect=[
                    "/load s_five",
                    "turn_a",
                    "/resume s_ten",
                    "turn_b",
                    "turn_c",
                    "turn_blocked",
                    "exit",
                ],
            ):
                result = asyncio.run(
                    main.terminal_chat(
                        sessions_dir=sessions_dir,
                        workspace_dir=root,
                        max_turns=2,
                        max_cost=0.20,
                        streaming=False,
                        provider=provider,
                        stdout=out,
                    )
                )

        rendered = out.getvalue()
        self.assertEqual(provider.calls, 3)
        self.assertIn("Agente: ok_1", rendered)
        self.assertIn("Agente: ok_2", rendered)
        self.assertIn("Agente: ok_3", rendered)
        self.assertIn("[Limite atingido]:", rendered)
        self.assertEqual(result["raw_agent_memory"]["turns"], 12)
        self.assertAlmostEqual(result["raw_agent_memory"]["estimated_cost"], 1.10)

    def test_interactive_and_headless_bootstrap_parity(self) -> None:
        from tools import TOOL_SCHEMAS

        class _InspectionProvider:
            model = "fake-inspect"

            def __init__(self) -> None:
                self.seen_system: list[str] = []
                self.seen_tool_names: list[list[str]] = []

            async def complete(
                self,
                messages: list[dict[str, object]],
                tools: list[dict[str, object]],
            ) -> ModelResponse:
                self.seen_system.append(str(messages[0]["content"]))
                self.seen_tool_names.append([str(t["name"]) for t in tools])
                tools.append({"name": "mutated_marker"})
                return ModelResponse(content="pronto", cost=0.01)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            (root / "AGENTS.md").write_text("PARITY_RULE: use pytest always", encoding="utf-8")

            baseline_len = len(TOOL_SCHEMAS)
            headless_provider = _InspectionProvider()
            h_out = io.StringIO()
            h_err = io.StringIO()
            headless_res = asyncio.run(
                headless.run_headless(
                    "olá",
                    workspace_dir=root,
                    sessions_dir=root / "h_sessions",
                    disabled_guardrails=["loop_detection"],
                    provider=headless_provider,
                    stdout=h_out,
                    stderr=h_err,
                )
            )
            self.assertEqual(headless_res.exit_code, headless.EXIT_SUCCESS)
            self.assertEqual(len(TOOL_SCHEMAS), baseline_len)

            interactive_provider = _InspectionProvider()
            i_out = io.StringIO()
            i_err = io.StringIO()
            with mock.patch("builtins.input", side_effect=["olá", "exit"]):
                asyncio.run(
                    main.terminal_chat(
                        workspace_dir=root,
                        sessions_dir=root / "i_sessions",
                        disabled_guardrails=["loop_detection"],
                        streaming=False,
                        provider=interactive_provider,
                        stdout=i_out,
                        stderr=i_err,
                    )
                )

            self.assertEqual(len(TOOL_SCHEMAS), baseline_len)
            self.assertEqual(headless_provider.seen_system, interactive_provider.seen_system)
            self.assertIn("PARITY_RULE: use pytest always", interactive_provider.seen_system[0])

        with self.assertRaises(ValueError):
            guardrails.GuardrailsConfig.from_env_with_disabled(["nonexistent_guardrail"])

        with mock.patch("providers.get_provider", side_effect=AssertionError("provider should not be called")):
            with self.assertRaises(ValueError):
                asyncio.run(headless.run_headless("oi", max_turns=0))
            with self.assertRaises(ValueError):
                asyncio.run(main.terminal_chat(max_cost=-1.0))

    def test_cli_choice_tuples_match_authoritative_module_constants(self) -> None:
        self.assertEqual(main._THEME_CHOICES, ui.THEME_NAMES)
        self.assertEqual(main._APPROVAL_MODE_CHOICES, permissions.APPROVAL_MODES)
        self.assertEqual(main._OUTPUT_FORMAT_CHOICES, headless.OUTPUT_FORMATS)
        self.assertEqual(main.GUARDRAIL_CHOICES, guardrails.GUARDRAIL_CHOICES)


if __name__ == "__main__":
    unittest.main()
