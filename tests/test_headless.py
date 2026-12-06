from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

import headless
import main
from providers import ReplayProvider, get_provider
from providers.base import ModelResponse, StreamChunk, ToolCall


FIXTURE_PATH = pathlib.Path(__file__).resolve().parent / "fixtures" / "sample_tool_session.json"
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class _FakeProvider:
    model = "fake-headless"

    def __init__(self, steps: list[ModelResponse | BaseException]) -> None:
        self._steps = list(steps)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        del messages, tools
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


class _FakeStreamingProvider:
    model = "fake-stream-headless"

    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        self._turns = list(turns)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        del messages, tools
        raise AssertionError("stream() should be used instead of complete()")

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[StreamChunk]:
        del messages, tools
        for chunk in self._turns.pop(0):
            yield chunk


class _TTYStdin(io.StringIO):
    def isatty(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> str:
        del size
        raise AssertionError("TTY stdin must never be read when -p has no prompt")


class _PipeStdin(io.StringIO):
    def isatty(self) -> bool:
        return False


class TestHeadlessArgsAndPrompt(unittest.TestCase):
    def test_parse_args_headless_flags_and_defaults(self) -> None:
        default_args = main.parse_args([])
        self.assertIsNone(default_args.print_prompt)
        self.assertEqual(default_args.output_format, "text")
        self.assertIsNone(default_args.max_turns)
        self.assertIsNone(default_args.max_cost)

        pipe_args = main.parse_args(["-p", "--output-format", "json"])
        self.assertEqual(pipe_args.print_prompt, "")
        self.assertEqual(pipe_args.output_format, "json")

        full_args = main.parse_args(
            [
                "--print",
                "Analise o repo",
                "--output-format",
                "stream-json",
                "--max-turns",
                "7",
                "--max-cost",
                "0.25",
            ]
        )
        self.assertEqual(full_args.print_prompt, "Analise o repo")
        self.assertEqual(full_args.output_format, "stream-json")
        self.assertEqual(full_args.max_turns, 7)
        self.assertAlmostEqual(full_args.max_cost, 0.25)

    def test_resolve_headless_prompt_handles_arg_pipe_combined_empty_and_tty(self) -> None:
        self.assertEqual(headless.resolve_headless_prompt("  olá  ", _TTYStdin("")), "olá")
        self.assertEqual(headless.resolve_headless_prompt("", _PipeStdin("  via pipe \n")), "via pipe")
        self.assertEqual(
            headless.resolve_headless_prompt("instrução", _PipeStdin("contexto")),
            "instrução\n\ncontexto",
        )
        with self.assertRaises(ValueError):
            headless.resolve_headless_prompt("   ", _PipeStdin("   \n"))
        with self.assertRaises(ValueError):
            headless.resolve_headless_prompt("", _TTYStdin(""))


class TestHeadlessFormatsAndExitCodes(unittest.TestCase):
    def test_text_json_and_stream_json_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            (root / "hello.txt").write_text("conteúdo ok\n", encoding="utf-8")
            sessions_dir = root / "sessions"

            # 1) text format with read-only tool (auto_approve=False allowed)
            out_text = io.StringIO()
            err_text = io.StringIO()
            p1 = _FakeProvider(
                [
                    ModelResponse(
                        content="",
                        tool_calls=[ToolCall(id="r1", name="read_file", args={"path": "hello.txt"})],
                        cost=0.01,
                    ),
                    ModelResponse(content="Resposta final limpa.", cost=0.02),
                ]
            )
            res_text = asyncio.run(
                headless.run_headless(
                    "Leia hello.txt",
                    output_format="text",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=p1,
                    auto_approve=False,
                    checkpointing=False,
                    stdout=out_text,
                    stderr=err_text,
                )
            )
            self.assertEqual(res_text.exit_code, 0)
            self.assertEqual(out_text.getvalue(), "Resposta final limpa.\n")
            self.assertEqual(err_text.getvalue(), "")
            self.assertNotIn("\x1b", out_text.getvalue())

            # 2) json format
            out_json = io.StringIO()
            p2 = _FakeProvider(
                [
                    ModelResponse(
                        content="",
                        tool_calls=[ToolCall(id="r2", name="read_file", args={"path": "hello.txt"})],
                        cost=0.03,
                    ),
                    ModelResponse(content="JSON ok", cost=0.04),
                ]
            )
            res_json = asyncio.run(
                headless.run_headless(
                    "Leia",
                    output_format="json",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=p2,
                    checkpointing=False,
                    stdout=out_json,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res_json.exit_code, 0)
            payload = json.loads(out_json.getvalue().strip())
            self.assertEqual(
                set(payload.keys()),
                {"result", "session_id", "turns", "cost", "tool_calls", "error"},
            )
            self.assertEqual(payload["result"], "JSON ok")
            self.assertEqual(payload["turns"], 2)
            self.assertAlmostEqual(payload["cost"], 0.07)
            self.assertIsNone(payload["error"])
            self.assertEqual(len(payload["tool_calls"]), 1)
            self.assertEqual(payload["tool_calls"][0]["name"], "read_file")
            self.assertIn("conteúdo ok", payload["tool_calls"][0]["output"])

            # 3) stream-json format
            out_stream = io.StringIO()
            p3 = _FakeStreamingProvider(
                [
                    [
                        StreamChunk(text_delta="Parcial "),
                        StreamChunk(
                            response=ModelResponse(
                                content="Parcial ",
                                tool_calls=[ToolCall(id="s1", name="read_file", args={"path": "hello.txt"})],
                                cost=0.01,
                            )
                        ),
                    ],
                    [
                        StreamChunk(text_delta="Pronto!"),
                        StreamChunk(response=ModelResponse(content="Pronto!", cost=0.02)),
                    ],
                ]
            )
            res_stream = asyncio.run(
                headless.run_headless(
                    "Stream",
                    output_format="stream-json",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=p3,
                    checkpointing=False,
                    stdout=out_stream,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res_stream.exit_code, 0)
            events = [json.loads(line) for line in out_stream.getvalue().strip().splitlines()]
            types = [ev["type"] for ev in events]
            self.assertEqual(types, ["token", "tool_start", "tool_end", "token", "final"])
            self.assertEqual(events[-1]["text"], "Pronto!")
            self.assertEqual(events[-1]["turns"], 2)
            self.assertAlmostEqual(events[-1]["cost"], 0.03)

    def test_exit_code_1_on_errors_and_invalid_cli_params(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"

            out_err = io.StringIO()
            res_exc = asyncio.run(
                headless.run_headless(
                    "Falhar",
                    output_format="json",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=_FakeProvider([RuntimeError("provider down")]),
                    checkpointing=False,
                    stdout=out_err,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res_exc.exit_code, 1)
            err_json = json.loads(out_err.getvalue().strip())
            self.assertIn("provider down", err_json["error"])
            self.assertEqual(err_json["result"], "")

            out_missing = io.StringIO()
            res_missing = asyncio.run(
                headless.run_headless(
                    "Oi",
                    output_format="json",
                    session_id="does_not_exist",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=_FakeProvider([]),
                    checkpointing=False,
                    stdout=out_missing,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res_missing.exit_code, 1)
            self.assertIn("does_not_exist", json.loads(out_missing.getvalue())["error"])

        for bad_argv in (
            ["-p", "   "],
            ["-p", "oi", "--max-turns", "0"],
            ["-p", "oi", "--max-cost", "-1"],
            ["-p", "oi", "--max-cost", "nan"],
        ):
            out = io.StringIO()
            err = io.StringIO()
            with (
                mock.patch("sys.stdin", _PipeStdin("")),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                code = main.cli(bad_argv + ["--output-format", "json"])
            self.assertEqual(code, 1, bad_argv)
            self.assertTrue(json.loads(out.getvalue())["error"])

    def test_exit_code_2_on_max_turns_and_max_cost_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"
            (root / "a.txt").write_text("ok", encoding="utf-8")

            p_turns = _FakeProvider(
                [
                    ModelResponse(
                        content="",
                        tool_calls=[ToolCall(id="t1", name="read_file", args={"path": "a.txt"})],
                        cost=0.01,
                    ),
                    ModelResponse(content="nunca chega"),
                ]
            )
            out_turns = io.StringIO()
            res_turns = asyncio.run(
                headless.run_headless(
                    "Loop",
                    output_format="json",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=p_turns,
                    max_turns=1,
                    checkpointing=False,
                    stdout=out_turns,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res_turns.exit_code, 2)
            self.assertIsNotNone(res_turns.persisted_file)
            assert res_turns.persisted_file is not None
            self.assertTrue(res_turns.persisted_file.is_file())
            self.assertIn("max_turns", json.loads(out_turns.getvalue())["error"])

            p_cost = _FakeProvider(
                [
                    ModelResponse(
                        content="",
                        tool_calls=[ToolCall(id="c1", name="read_file", args={"path": "a.txt"})],
                        cost=0.60,
                    ),
                    ModelResponse(content="nunca chega"),
                ]
            )
            out_cost = io.StringIO()
            res_cost = asyncio.run(
                headless.run_headless(
                    "Caro",
                    output_format="stream-json",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=p_cost,
                    max_cost=0.50,
                    checkpointing=False,
                    stdout=out_cost,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res_cost.exit_code, 2)
            lines = [json.loads(line) for line in out_cost.getvalue().strip().splitlines()]
            self.assertEqual(lines[-1]["type"], "error")
            self.assertEqual(lines[-1]["exit_code"], 2)
            self.assertIn("max_cost", lines[-1]["error"])

    def test_exit_code_3_refuses_side_effects_and_subagent_without_auto_approve(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"
            target = root / "blocked.txt"

            p_direct = _FakeProvider(
                [
                    ModelResponse(
                        content="",
                        tool_calls=[
                            ToolCall(id="w1", name="write_file", args={"path": "blocked.txt", "content": "nope"}),
                        ],
                        cost=0.01,
                    ),
                    ModelResponse(content="Não pude escrever sem aprovação."),
                ]
            )
            out = io.StringIO()
            err = io.StringIO()
            with mock.patch("builtins.input", side_effect=AssertionError("input() must never be called")):
                res = asyncio.run(
                    headless.run_headless(
                        "Escreva blocked.txt",
                        output_format="json",
                        sessions_dir=sessions_dir,
                        workspace_dir=root,
                        provider=p_direct,
                        auto_approve=False,
                        checkpointing=False,
                        stdout=out,
                        stderr=err,
                    )
                )
            self.assertEqual(res.exit_code, 3)
            self.assertFalse(target.exists())
            payload = json.loads(out.getvalue())
            self.assertIn("write_file", payload["error"])
            self.assertIn("recusada", payload["tool_calls"][0]["output"].lower())

            # Subagent refusal also triggers exit code 3 without calling input()
            p_sub = _FakeProvider(
                [
                    ModelResponse(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id="sub1",
                                name="spawn_subagent",
                                args={"task": "escrever arquivo", "name": "worker"},
                            )
                        ],
                    ),
                    ModelResponse(
                        content="",
                        tool_calls=[
                            ToolCall(id="sw1", name="write_file", args={"path": "sub.txt", "content": "no"})
                        ],
                    ),
                    ModelResponse(content="sub terminou recusado"),
                    ModelResponse(content="pai terminou"),
                ]
            )
            with mock.patch("builtins.input", side_effect=AssertionError("input() must never be called")):
                res_sub = asyncio.run(
                    headless.run_headless(
                        "Delegue escrita",
                        output_format="text",
                        sessions_dir=sessions_dir,
                        workspace_dir=root,
                        provider=p_sub,
                        auto_approve=False,
                        checkpointing=False,
                        stdout=io.StringIO(),
                        stderr=io.StringIO(),
                    )
                )
            self.assertEqual(res_sub.exit_code, 3)
            self.assertFalse((root / "sub.txt").exists())

    def test_guardrails_and_secrets_redaction_hold_in_auto_approve(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            (root / ".env").write_text("API_SECRET=super_secret_token_987\n", encoding="utf-8")
            (root / "notes.txt").write_text("OPENAI_API_KEY=sk-proj-1234567890abcdef\n", encoding="utf-8")

            provider = _FakeProvider(
                [
                    ModelResponse(
                        content="",
                        tool_calls=[
                            ToolCall(id="g1", name="bash", args={"cmd": "git reset --hard"}),
                            ToolCall(id="g2", name="read_file", args={"path": ".env"}),
                            ToolCall(id="g3", name="read_file", args={"path": "notes.txt"}),
                        ],
                    ),
                    ModelResponse(content="Concluído."),
                ]
            )
            out = io.StringIO()
            res = asyncio.run(
                headless.run_headless(
                    "Teste guardrails",
                    output_format="json",
                    sessions_dir=root / "sessions",
                    workspace_dir=root,
                    provider=provider,
                    auto_approve=True,
                    checkpointing=False,
                    stdout=out,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res.exit_code, 0)
            raw_json = out.getvalue()
            self.assertNotIn("sk-proj-1234567890abcdef", raw_json)
            self.assertNotIn("super_secret_token_987", raw_json)
            payload = json.loads(raw_json)
            self.assertIn("blocked", payload["tool_calls"][0]["output"].lower())
            self.assertIn("blocked", payload["tool_calls"][1]["output"].lower())
            self.assertIn("[REDACTED]", payload["tool_calls"][2]["output"])

    def test_session_persistence_and_resume_via_session_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"

            res1 = asyncio.run(
                headless.run_headless(
                    "Primeiro turno",
                    output_format="json",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=_FakeProvider([ModelResponse(content="Resp 1", cost=0.05)]),
                    checkpointing=False,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res1.exit_code, 0)
            assert res1.session_id is not None

            out2 = io.StringIO()
            res2 = asyncio.run(
                headless.run_headless(
                    "Segundo turno",
                    output_format="json",
                    session_id=res1.session_id,
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=_FakeProvider([ModelResponse(content="Resp 2", cost=0.07)]),
                    max_turns=1,
                    checkpointing=False,
                    stdout=out2,
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res2.exit_code, 0)
            self.assertEqual(res2.session_id, res1.session_id)
            self.assertEqual(res2.turns, 1)
            self.assertAlmostEqual(res2.cost, 0.07)

            res_last = asyncio.run(
                headless.run_headless(
                    "Terceiro turno",
                    output_format="text",
                    session_id="last",
                    sessions_dir=sessions_dir,
                    workspace_dir=root,
                    provider=_FakeProvider([ModelResponse(content="Resp 3", cost=0.01)]),
                    checkpointing=False,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )
            )
            self.assertEqual(res_last.exit_code, 0)
            self.assertEqual(res_last.session_id, res1.session_id)


class TestHeadlessReplayAndSubprocess(unittest.TestCase):
    def test_replay_provider_via_factory_and_cli_headless(self) -> None:
        replay = get_provider("replay", model=str(FIXTURE_PATH))
        self.assertIsInstance(replay, ReplayProvider)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"
            out = io.StringIO()
            err = io.StringIO()
            with (
                mock.patch("sys.stdin", _TTYStdin("")),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                code = main.cli(
                    [
                        "-C",
                        str(root),
                        "--sessions-dir",
                        str(sessions_dir),
                        "--no-checkpoint",
                        "--provider",
                        "replay",
                        "--model",
                        str(FIXTURE_PATH),
                        "--auto-approve",
                        "--output-format",
                        "json",
                        "-p",
                        "Crie notes.txt e confirme o conteúdo.",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(err.getvalue(), "")
            payload = json.loads(out.getvalue().strip())
            self.assertEqual(payload["result"], "Arquivo notes.txt criado e validado.")
            self.assertEqual(payload["turns"], 3)
            self.assertAlmostEqual(payload["cost"], 0.0003)
            self.assertEqual([tc["name"] for tc in payload["tool_calls"]], ["write_file", "read_file"])
            self.assertEqual((root / "notes.txt").read_text(encoding="utf-8"), "offline replay ok\n")

    def test_piped_stdin_subprocess_non_tty_with_replay_provider(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            sessions_dir = root / "sessions"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "main.py"),
                    "-C",
                    str(root),
                    "--sessions-dir",
                    str(sessions_dir),
                    "--no-checkpoint",
                    "--provider",
                    "replay",
                    "--model",
                    str(FIXTURE_PATH),
                    "--auto-approve",
                    "--output-format",
                    "json",
                    "-p",
                ],
                input="Crie notes.txt e confirme o conteúdo.\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=REPO_ROOT,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout.strip())
            self.assertEqual(payload["result"], "Arquivo notes.txt criado e validado.")
            self.assertEqual((root / "notes.txt").read_text(encoding="utf-8"), "offline replay ok\n")


if __name__ == "__main__":
    unittest.main()
