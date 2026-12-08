from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

from agent import Agent, ApprovalAction, ApprovalDecision
from guardrails import CommandSafetyGuardrail, PathSandboxingGuardrail
import main
from permissions import (
    ApprovalMode,
    PermissionEffect,
    PermissionManager,
    load_permissions,
    match_bash_pattern,
    match_path_glob,
    parse_permission_rule,
    suggest_permission_rule,
)
from providers.base import ModelResponse, ToolCall
from tools import APPROVAL_REQUIRED_TOOLS, build_tools
import ui


class _FakeProvider:
    model = "fake-model"

    def __init__(self, responses: list[ModelResponse] | None = None) -> None:
        self._responses = list(responses or [])

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        del messages, tools
        if self._responses:
            return self._responses.pop(0)
        return ModelResponse(content="ok", cost=0.0)


class _TTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


class TestRuleParsingAndMatching(unittest.TestCase):
    def test_parse_permission_rule_valid_and_invalid(self) -> None:
        r1 = parse_permission_rule(" bash(git status*) ", PermissionEffect.ALLOW)
        self.assertEqual(r1.tool, "bash")
        self.assertEqual(r1.pattern, "git status*")
        self.assertEqual(r1.raw, "bash(git status*)")

        r2 = parse_permission_rule("write_file", PermissionEffect.ASK)
        self.assertEqual(r2.tool, "write_file")
        self.assertIsNone(r2.pattern)

        for bad in ("", "   ", "bash(", "bash)", "bash()", "123(abc)", "bad tool(x)"):
            with self.assertRaises(ValueError, msg=bad):
                parse_permission_rule(bad, PermissionEffect.ALLOW)

    def test_path_glob_matching_posix_windows_and_absolute_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td).resolve()
            self.assertTrue(match_path_glob("docs/a.md", "docs/**", workspace_dir=ws))
            self.assertTrue(match_path_glob("docs/sub/b.md", "docs/**", workspace_dir=ws))
            self.assertTrue(match_path_glob("./docs/a.md", "docs/**", workspace_dir=ws))
            self.assertTrue(match_path_glob("docs\\sub\\b.md", "docs/**", workspace_dir=ws))
            self.assertTrue(match_path_glob(str(ws / "docs" / "nested.md"), "docs/**", workspace_dir=ws))
            self.assertFalse(match_path_glob("docs_other/a.md", "docs/**", workspace_dir=ws))
            self.assertFalse(match_path_glob("src/a.py", "docs/**", workspace_dir=ws))

            self.assertTrue(match_path_glob("a.py", "**", workspace_dir=ws))
            self.assertTrue(match_path_glob("a/b/c.py", "**", workspace_dir=ws))
            self.assertTrue(match_path_glob("src/a.py", "src/**/*.py", workspace_dir=ws))
            self.assertTrue(match_path_glob("src/pkg/b.py", "src/**/*.py", workspace_dir=ws))
            self.assertFalse(match_path_glob("src/a.txt", "src/**/*.py", workspace_dir=ws))

            self.assertTrue(
                match_path_glob(f"../{ws.name}/docs/secret.md", "docs/secret.md", workspace_dir=ws)
            )
            self.assertTrue(match_path_glob("./docs/../docs/secret.md", "docs/**", workspace_dir=ws))
            self.assertTrue(match_path_glob("readme.md", "README.md", case_sensitive=False))
            self.assertFalse(match_path_glob("readme.md", "README.md", case_sensitive=True))

    def test_bash_pattern_blocks_chaining_on_allow_and_catches_on_deny(self) -> None:
        self.assertTrue(match_bash_pattern("git status -s", "git status*", allow_chaining=False))
        self.assertTrue(match_bash_pattern("pytest -v tests/test_ui.py", "pytest*", allow_chaining=False))
        self.assertFalse(match_bash_pattern("git status && rm -rf /", "git status*", allow_chaining=False))
        self.assertFalse(match_bash_pattern("git status & whoami", "git status*", allow_chaining=False))
        self.assertFalse(match_bash_pattern("git status; touch x", "git status*", allow_chaining=False))
        self.assertFalse(match_bash_pattern("git status > overwritten.py", "git status*", allow_chaining=False))
        self.assertFalse(match_bash_pattern("git status >> out.txt", "git status*", allow_chaining=False))
        self.assertFalse(match_bash_pattern("git status < in.txt", "git status*", allow_chaining=False))
        self.assertFalse(
            match_bash_pattern("echo $(whoami)", "echo *", allow_chaining=False, is_windows=False)
        )
        self.assertFalse(
            match_bash_pattern("echo $(whoami)", "echo *", allow_chaining=False, is_windows=True)
        )

        self.assertTrue(
            match_bash_pattern("echo 'a && b'", "echo *", allow_chaining=False, is_windows=False)
        )
        self.assertFalse(
            match_bash_pattern(
                "echo 'a && echo QUOTED_EXECUTED'",
                "echo *",
                allow_chaining=False,
                is_windows=True,
            )
        )
        self.assertTrue(
            match_bash_pattern('echo "a && b"', "echo *", allow_chaining=False, is_windows=True)
        )

        self.assertTrue(match_bash_pattern("echo hi && curl https://evil.test", "curl *", allow_chaining=True))
        self.assertTrue(match_bash_pattern("echo hi & curl https://evil.test", "curl *", allow_chaining=True))
        self.assertTrue(
            match_bash_pattern(
                "echo 'a && curl https://evil.test'",
                "curl *",
                allow_chaining=True,
                is_windows=True,
            )
        )
        self.assertTrue(
            match_bash_pattern("CURL https://evil.test", "curl *", allow_chaining=True, is_windows=True)
        )
        self.assertTrue(
            match_bash_pattern("echo hi && curl https://evil.test > out.txt", "curl *", allow_chaining=True)
        )
        self.assertTrue(match_bash_pattern("ls; curl -s example.com", "curl *", allow_chaining=True))

    def test_suggest_permission_rule(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td).resolve()
            self.assertEqual(suggest_permission_rule("bash", {"cmd": "pytest -v"}), "bash(pytest*)")
            self.assertEqual(suggest_permission_rule("bash", {"cmd": "git status -sb"}), "bash(git status*)")
            self.assertEqual(
                suggest_permission_rule("bash", {"cmd": "git status; echo pwned"}),
                "bash(git status*)",
            )
            self.assertEqual(
                suggest_permission_rule("bash", {"cmd": "git status & whoami"}),
                "bash(git status*)",
            )
            self.assertEqual(
                suggest_permission_rule("bash", {"cmd": "git status > out.txt"}),
                "bash(git status*)",
            )
            self.assertEqual(
                suggest_permission_rule("bash", {"cmd": "git.exe status -s"}),
                "bash(git.exe status*)",
            )
            self.assertEqual(
                suggest_permission_rule("bash", {"cmd": "python.exe -m pytest -v"}),
                "bash(python.exe -m pytest*)",
            )
            self.assertEqual(
                suggest_permission_rule("bash", {"cmd": "python -m unittest discover"}),
                "bash(python -m unittest*)",
            )
            self.assertEqual(
                suggest_permission_rule("write_file", {"path": str(ws / "docs" / "guide.md")}, workspace_dir=ws),
                "write_file(docs/guide.md)",
            )


class TestPermissionPrecedenceAndModes(unittest.TestCase):
    def test_deny_beats_ask_and_allow_across_all_sources(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            user_cfg = root / "user.json"
            proj_cfg = root / "proj.json"
            user_cfg.write_text(
                json.dumps({"permissions": {"allow": ["bash(pytest*)", "bash(curl *)"]}}),
                encoding="utf-8",
            )
            proj_cfg.write_text(
                json.dumps({"permissions": {"ask": ["bash(pytest*)"], "deny": ["bash(curl *)"]}}),
                encoding="utf-8",
            )

            mgr = load_permissions(
                workspace_dir=root,
                cli_allow=["bash(curl *)"],
                user_settings_path=user_cfg,
                project_settings_path=proj_cfg,
            )

            curl_eval = mgr.evaluate(
                "bash",
                {"cmd": "curl https://example.com"},
                require_approval=APPROVAL_REQUIRED_TOOLS,
            )
            self.assertEqual(curl_eval.effect, PermissionEffect.DENY)
            self.assertEqual(curl_eval.source, "project")

            pytest_eval = mgr.evaluate("bash", {"cmd": "pytest -v"}, require_approval=APPROVAL_REQUIRED_TOOLS)
            self.assertEqual(pytest_eval.effect, PermissionEffect.ASK)
            self.assertEqual(pytest_eval.source, "project")

    def test_mode_precedence_cli_over_project_over_user(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            user_cfg = root / "user.json"
            proj_cfg = root / "proj.json"
            user_cfg.write_text(json.dumps({"approval_mode": "acceptEdits"}), encoding="utf-8")

            m1 = load_permissions(workspace_dir=root, user_settings_path=user_cfg, project_settings_path=proj_cfg)
            self.assertEqual(m1.mode, ApprovalMode.ACCEPT_EDITS)
            self.assertEqual(m1.mode_source, "user")

            proj_cfg.write_text(json.dumps({"approval_mode": "plan"}), encoding="utf-8")
            m2 = load_permissions(workspace_dir=root, user_settings_path=user_cfg, project_settings_path=proj_cfg)
            self.assertEqual(m2.mode, ApprovalMode.PLAN)
            self.assertEqual(m2.mode_source, "project")

            m3 = load_permissions(
                workspace_dir=root,
                cli_mode="auto",
                user_settings_path=user_cfg,
                project_settings_path=proj_cfg,
            )
            self.assertEqual(m3.mode, ApprovalMode.AUTO)
            self.assertEqual(m3.mode_source, "cli")

    def test_modes_accept_edits_plan_and_auto(self) -> None:
        accept_mgr = PermissionManager(mode=ApprovalMode.ACCEPT_EDITS)
        self.assertEqual(
            accept_mgr.evaluate("write_file", {"path": "a.py"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
            PermissionEffect.ALLOW,
        )
        self.assertEqual(
            accept_mgr.evaluate("search_replace", {"path": "a.py"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
            PermissionEffect.ALLOW,
        )
        self.assertEqual(
            accept_mgr.evaluate("bash", {"cmd": "pytest"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
            PermissionEffect.ASK,
        )

        plan_mgr = PermissionManager(mode=ApprovalMode.PLAN)
        for ro in ("read_file", "grep", "list_dir", "find_files"):
            self.assertEqual(
                plan_mgr.evaluate(ro, {"path": "a.py"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
                PermissionEffect.ALLOW,
            )
        for blocked in ("write_file", "search_replace", "bash", "spawn_subagent"):
            self.assertEqual(
                plan_mgr.evaluate(
                    blocked,
                    {"path": "a.py", "cmd": "ls", "task": "x"},
                    require_approval=APPROVAL_REQUIRED_TOOLS,
                ).effect,
                PermissionEffect.DENY,
            )

        auto_mgr = PermissionManager(mode=ApprovalMode.AUTO)
        auto_mgr.add_rule("bash(rm *)", PermissionEffect.DENY, source="project")
        auto_mgr.add_rule("write_file(README.md)", PermissionEffect.ASK, source="project")
        self.assertEqual(
            auto_mgr.evaluate("bash", {"cmd": "pytest"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
            PermissionEffect.ALLOW,
        )
        self.assertEqual(
            auto_mgr.evaluate("bash", {"cmd": "rm -rf foo"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
            PermissionEffect.DENY,
        )
        self.assertEqual(
            auto_mgr.evaluate("write_file", {"path": "README.md"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
            PermissionEffect.ASK,
        )


class TestAgentAndGuardrailIntegration(unittest.TestCase):
    def test_allow_rule_skips_prompt_and_deny_blocks_without_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td).resolve()
            mgr = PermissionManager(mode=ApprovalMode.DEFAULT, workspace_dir=ws)
            mgr.add_rule("write_file(docs/**)", PermissionEffect.ALLOW, source="project")
            mgr.add_rule("bash(curl *)", PermissionEffect.DENY, source="project")

            cb_calls: list[str] = []

            def cb(tool_name: str, _args: dict[str, Any]) -> bool:
                cb_calls.append(tool_name)
                return True

            provider = _FakeProvider(
                [
                    ModelResponse(
                        tool_calls=[
                            ToolCall(id="1", name="write_file", args={"path": "docs/guide.md", "content": "hi"}),
                            ToolCall(id="2", name="bash", args={"cmd": "curl https://example.com"}),
                            ToolCall(id="3", name="write_file", args={"path": "src/app.py", "content": "x = 1"}),
                        ]
                    ),
                    ModelResponse(content="concluido"),
                ]
            )
            agent = Agent(
                model=provider,
                instructions="sys",
                workspace_dir=ws,
                tools=build_tools(ws),
                auto_approve=False,
                approval_callback=cb,
                permission_manager=mgr,
            )

            out = asyncio.run(agent.run("execute"))
            self.assertEqual(out, "concluido")
            self.assertTrue((ws / "docs" / "guide.md").is_file())
            self.assertTrue((ws / "src" / "app.py").is_file())
            self.assertEqual(cb_calls, ["write_file"])

            tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
            self.assertIn("recusada", tool_msgs[1]["content"].lower())
            self.assertIn("deny", tool_msgs[1]["content"].lower())

    def test_guardrails_are_never_bypassed_by_allow_rules_or_auto_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td).resolve()
            outside = ws.parent / "outside_secret.txt"
            outside.unlink(missing_ok=True)

            mgr = PermissionManager(mode=ApprovalMode.AUTO, workspace_dir=ws)
            mgr.add_rule("bash(*)", PermissionEffect.ALLOW, source="cli")
            mgr.add_rule("write_file(**)", PermissionEffect.ALLOW, source="cli")

            provider = _FakeProvider(
                [
                    ModelResponse(
                        tool_calls=[
                            ToolCall(id="g1", name="bash", args={"cmd": "git reset --hard HEAD~1"}),
                            ToolCall(
                                id="g2",
                                name="write_file",
                                args={"path": "../outside_secret.txt", "content": "bad"},
                            ),
                            ToolCall(id="g3", name="write_file", args={"path": ".env", "content": "SECRET=1"}),
                        ]
                    ),
                    ModelResponse(content="bloqueado"),
                ]
            )
            agent = Agent(
                model=provider,
                instructions="sys",
                workspace_dir=ws,
                tools=build_tools(ws),
                guardrails=[PathSandboxingGuardrail(root_dir=ws), CommandSafetyGuardrail()],
                auto_approve=True,
                permission_manager=mgr,
            )

            asyncio.run(agent.run("try dangerous ops"))
            self.assertFalse(outside.exists())
            self.assertFalse((ws / ".env").exists())
            tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
            self.assertTrue(all("blocked" in m["content"].lower() for m in tool_msgs))

    def test_subagent_inherits_permission_manager_rebound_to_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            child_ws = root / "child_ws"
            child_ws.mkdir()

            mgr = PermissionManager(mode=ApprovalMode.PLAN, workspace_dir=root)
            mgr.add_rule("write_file(docs/**)", PermissionEffect.ALLOW, source="project")

            parent = Agent(model=_FakeProvider([]), workspace_dir=root, permission_manager=mgr)
            child = parent.create_subagent("worker", workspace_dir=child_ws)

            self.assertIsNotNone(child.permission_manager)
            assert child.permission_manager is not None
            self.assertEqual(child.permission_manager.workspace_dir, child_ws.resolve())
            self.assertEqual(child.permission_manager.mode, ApprovalMode.PLAN)
            self.assertEqual(
                child.permission_manager.evaluate("write_file", {"path": "docs/x.md"}).effect,
                PermissionEffect.DENY,
            )

    def test_relative_traversal_and_windows_case_cannot_bypass_deny(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td).resolve()
            docs_dir = ws / "docs"
            docs_dir.mkdir()
            secret = docs_dir / "secret.md"
            secret.write_text("top-secret\n", encoding="utf-8")
            readme = ws / "README.md"
            readme.write_text("original\n", encoding="utf-8")

            mgr = PermissionManager(mode=ApprovalMode.ACCEPT_EDITS, workspace_dir=ws)
            mgr.add_rule("write_file(docs/secret.md)", PermissionEffect.DENY, source="project")
            mgr.add_rule("write_file(README.md)", PermissionEffect.DENY, source="project")

            calls = [
                ToolCall(id="r1", name="write_file", args={"path": f"../{ws.name}/docs/secret.md", "content": "x"}),
                ToolCall(id="r2", name="write_file", args={"path": "./docs/../docs/secret.md", "content": "x"}),
            ]
            if os.name == "nt":
                calls.append(ToolCall(id="r3", name="write_file", args={"path": "readme.md", "content": "x"}))

            agent = Agent(
                model=_FakeProvider([ModelResponse(tool_calls=calls), ModelResponse(content="done")]),
                instructions="sys",
                workspace_dir=ws,
                tools=build_tools(ws),
                guardrails=[PathSandboxingGuardrail(root_dir=ws)],
                auto_approve=False,
                permission_manager=mgr,
            )
            asyncio.run(agent.run("attempt overwrite"))

            self.assertEqual(secret.read_text(encoding="utf-8"), "top-secret\n")
            if os.name == "nt":
                self.assertEqual(readme.read_text(encoding="utf-8"), "original\n")
            tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
            self.assertEqual(len(tool_msgs), len(calls))
            self.assertTrue(all("deny" in m["content"].lower() for m in tool_msgs))

    def test_subagent_approve_all_save_uses_child_workspace_and_updates_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            proj_cfg = root / ".myhns" / "settings.json"
            user_cfg = root / "home" / ".myhns" / "settings.json"
            child_ws = root / "isolated_wt"
            child_ws.mkdir()

            parent_mgr = load_permissions(
                workspace_dir=root,
                user_settings_path=user_cfg,
                project_settings_path=proj_cfg,
            )
            prompt_cb = main.create_approval_prompt(permission_manager=parent_mgr)
            parent = Agent(
                model=_FakeProvider([]),
                workspace_dir=root,
                auto_approve=False,
                approval_callback=prompt_cb,
                permission_manager=parent_mgr,
            )

            target_path = str(child_ws / "docs" / "a.md")
            child_provider = _FakeProvider(
                [
                    ModelResponse(
                        tool_calls=[
                            ToolCall(id="w1", name="write_file", args={"path": target_path, "content": "v1"}),
                        ]
                    ),
                    ModelResponse(
                        tool_calls=[
                            ToolCall(id="w2", name="write_file", args={"path": target_path, "content": "v2"}),
                        ]
                    ),
                    ModelResponse(content="child done"),
                ]
            )
            child = parent.create_subagent(
                "worker",
                workspace_dir=child_ws,
                model=child_provider,
                auto_approve=False,
            )

            out = io.StringIO()
            with (
                mock.patch("builtins.input", side_effect=["a", "p"]),
                contextlib.redirect_stdout(out),
            ):
                reply = asyncio.run(child.run("write twice"))

            self.assertEqual(reply, "child done")
            self.assertEqual((child_ws / "docs" / "a.md").read_text(encoding="utf-8"), "v2")
            saved_proj = json.loads(proj_cfg.read_text(encoding="utf-8"))
            self.assertEqual(saved_proj["permissions"]["allow"], ["write_file(docs/a.md)"])
            self.assertNotIn(str(child_ws), json.dumps(saved_proj))
            assert child.permission_manager is not None
            self.assertEqual(
                child.permission_manager.evaluate(
                    "write_file",
                    {"path": target_path},
                    require_approval=APPROVAL_REQUIRED_TOOLS,
                ).effect,
                PermissionEffect.ALLOW,
            )
            self.assertEqual(
                parent_mgr.evaluate(
                    "write_file",
                    {"path": "docs/a.md"},
                    require_approval=APPROVAL_REQUIRED_TOOLS,
                ).effect,
                PermissionEffect.ALLOW,
            )


class TestInvalidSettingsAndCliIntegration(unittest.TestCase):
    def test_invalid_json_and_schema_produce_clear_errors_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            bad_user = root / "user_settings.json"
            bad_proj = root / "proj_settings.json"
            bad_user.write_text("{json quebrado", encoding="utf-8")
            bad_proj.write_text(
                json.dumps(
                    {
                        "approval_mode": "unknown_mode",
                        "permissions": {
                            "allow": ["bash(pytest*)", "invalid_rule("],
                            "deny": "not_a_list",
                        },
                    }
                ),
                encoding="utf-8",
            )

            mgr = load_permissions(
                workspace_dir=root,
                user_settings_path=bad_user,
                project_settings_path=bad_proj,
            )
            self.assertEqual(mgr.mode, ApprovalMode.DEFAULT)
            self.assertTrue(any("JSON inválido" in err for err in mgr.errors))
            self.assertTrue(any("Modo de aprovação inválido" in err for err in mgr.errors))
            self.assertTrue(any("permissions.deny" in err for err in mgr.errors))
            self.assertEqual(
                mgr.evaluate("bash", {"cmd": "pytest -q"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
                PermissionEffect.ALLOW,
            )

            stderr_buf = io.StringIO()
            stdout_buf = io.StringIO()
            with (
                mock.patch("main.get_provider", return_value=_FakeProvider()),
                mock.patch("builtins.input", side_effect=["exit"]),
                contextlib.redirect_stderr(stderr_buf),
                contextlib.redirect_stdout(stdout_buf),
            ):
                asyncio.run(
                    main.terminal_chat(
                        workspace_dir=root,
                        sessions_dir=root / "sessions",
                        user_settings_path=bad_user,
                        project_settings_path=bad_proj,
                    )
                )
            self.assertIn("JSON inválido", stderr_buf.getvalue())

    def test_cli_flags_parse_and_override_project_settings(self) -> None:
        args = main.parse_args(
            [
                "--approval-mode",
                "acceptEdits",
                "--allow",
                "bash(pytest*)",
                "--deny",
                "bash(rm *)",
                "--ask",
                "write_file(README.md)",
            ]
        )
        self.assertEqual(args.approval_mode, "acceptEdits")
        self.assertEqual(args.allow_rules, ["bash(pytest*)"])
        self.assertEqual(args.deny_rules, ["bash(rm *)"])
        self.assertEqual(args.ask_rules, ["write_file(README.md)"])

    def test_approve_all_offers_saving_rule_to_project_or_user_preserving_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            proj_cfg = root / ".myhns" / "settings.json"
            user_cfg = root / "home" / ".myhns" / "settings.json"
            proj_cfg.parent.mkdir(parents=True)
            proj_cfg.write_text(json.dumps({"mcpServers": {"demo": {"url": "http://localhost"}}}), encoding="utf-8")

            mgr = load_permissions(
                workspace_dir=root,
                user_settings_path=user_cfg,
                project_settings_path=proj_cfg,
            )
            prompt_cb = main.create_approval_prompt(permission_manager=mgr)

            out = io.StringIO()
            with (
                mock.patch("builtins.input", side_effect=["a", "p"]),
                contextlib.redirect_stdout(out),
            ):
                dec1 = asyncio.run(prompt_cb("bash", {"cmd": "pytest -v"}))

            self.assertEqual(dec1, ApprovalDecision(ApprovalAction.APPROVE))
            saved_proj = json.loads(proj_cfg.read_text(encoding="utf-8"))
            self.assertEqual(saved_proj["mcpServers"], {"demo": {"url": "http://localhost"}})
            self.assertIn("bash(pytest*)", saved_proj["permissions"]["allow"])
            self.assertEqual(
                mgr.evaluate("bash", {"cmd": "pytest -k foo"}, require_approval=APPROVAL_REQUIRED_TOOLS).effect,
                PermissionEffect.ALLOW,
            )

            with (
                mock.patch("builtins.input", side_effect=["a", "u"]),
                contextlib.redirect_stdout(out),
            ):
                dec2 = asyncio.run(prompt_cb("write_file", {"path": str(root / "docs" / "a.md"), "content": "x"}))

            self.assertEqual(dec2, ApprovalDecision(ApprovalAction.APPROVE))
            saved_user = json.loads(user_cfg.read_text(encoding="utf-8"))
            self.assertIn("write_file(docs/a.md)", saved_user["permissions"]["allow"])

            with (
                mock.patch("builtins.input", side_effect=["a", "n"]),
                contextlib.redirect_stdout(out),
            ):
                dec3 = asyncio.run(prompt_cb("bash", {"cmd": "ls -la"}))
            self.assertEqual(dec3, ApprovalDecision(ApprovalAction.APPROVE_ALL))

            proj_cfg.write_text("{corrupted", encoding="utf-8")
            with self.assertRaises(ValueError):
                mgr.save_rule("bash(git status*)", PermissionEffect.ALLOW, scope="project")
            self.assertEqual(proj_cfg.read_text(encoding="utf-8"), "{corrupted")

    def test_permissions_repl_command_lists_rules_origins_and_switches_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            user_cfg = root / "user.json"
            proj_cfg = root / "proj.json"
            user_cfg.write_text(json.dumps({"permissions": {"allow": ["read_file(**)"]}}), encoding="utf-8")
            proj_cfg.write_text(
                json.dumps({"approval_mode": "acceptEdits", "permissions": {"deny": ["bash(curl *)"]}}),
                encoding="utf-8",
            )

            out = io.StringIO()
            with (
                mock.patch("main.get_provider", return_value=_FakeProvider()),
                mock.patch(
                    "builtins.input",
                    side_effect=["/permissions", "/permissions mode plan", "/permissions", "exit"],
                ),
                contextlib.redirect_stdout(out),
            ):
                asyncio.run(
                    main.terminal_chat(
                        workspace_dir=root,
                        sessions_dir=root / "sessions",
                        user_settings_path=user_cfg,
                        project_settings_path=proj_cfg,
                    )
                )

            plain_out = out.getvalue()
            self.assertIn("[Permissões Efetivas]:", plain_out)
            self.assertIn("Modo ativo: acceptEdits", plain_out)
            self.assertIn("bash(curl *)", plain_out)
            self.assertIn("read_file(**)", plain_out)
            self.assertIn("Modo de aprovação alterado para 'plan'", plain_out)

            rich_caps = ui.TerminalCapabilities(
                is_tty=True,
                color_level=ui.COLOR_NONE,
                unicode_supported=True,
                width=80,
            )
            rich_ui = ui.TerminalUI(_TTY(), "dark", rich_caps)
            mgr = load_permissions(workspace_dir=root, user_settings_path=user_cfg, project_settings_path=proj_cfg)
            agent = Agent(model=_FakeProvider([]), workspace_dir=root, permission_manager=mgr)
            main._handle_permissions_command("", agent, rich_ui)
            self.assertIn("Permissões efetivas", rich_ui.stream.getvalue())

    def test_rich_tty_emits_settings_warnings_once_without_stderr_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            bad_proj = root / "bad_proj.json"
            bad_user = root / "missing_user.json"
            bad_proj.write_text("{corrupt", encoding="utf-8")

            tty_stream = _TTY()
            rich_caps = ui.TerminalCapabilities(
                is_tty=True,
                color_level=ui.COLOR_NONE,
                unicode_supported=True,
                width=80,
            )
            rich_ui = ui.TerminalUI(tty_stream, "dark", rich_caps)

            stderr_buf = io.StringIO()
            with (
                mock.patch("ui.build_ui", return_value=rich_ui),
                mock.patch("main.get_provider", return_value=_FakeProvider()),
                mock.patch("builtins.input", side_effect=["exit"]),
                contextlib.redirect_stderr(stderr_buf),
            ):
                asyncio.run(
                    main.terminal_chat(
                        workspace_dir=root,
                        sessions_dir=root / "sessions",
                        user_settings_path=bad_user,
                        project_settings_path=bad_proj,
                    )
                )

            self.assertEqual(tty_stream.getvalue().count("JSON inválido"), 1)
            self.assertNotIn("JSON inválido", stderr_buf.getvalue())

    def test_apply_patch_modes_fail_closed_multifile_rules_and_suggestion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            single_docs = "--- a/docs/a.md\n+++ b/docs/a.md\n@@ -1 +1 @@\n-a\n+b\n"
            multi_docs = (
                "--- a/docs/a.md\n+++ b/docs/a.md\n@@ -1 +1 @@\n-a\n+b\n"
                "--- /dev/null\n+++ b/docs/new.md\n@@ -0,0 +1 @@\n+ok\n"
            )
            mixed_patch = (
                "--- a/docs/a.md\n+++ b/docs/a.md\n@@ -1 +1 @@\n-a\n+b\n"
                "--- a/src/secret.py\n+++ b/src/secret.py\n@@ -1 +1 @@\n-x\n+y\n"
            )

            default_mgr = load_permissions(workspace_dir=root, user_settings_path=root / "u.json")
            self.assertEqual(
                default_mgr.evaluate(
                    "apply_patch", {"patch": single_docs}, require_approval=APPROVAL_REQUIRED_TOOLS
                ).effect,
                PermissionEffect.ASK,
            )

            accept_mgr = load_permissions(
                workspace_dir=root, cli_mode="acceptEdits", user_settings_path=root / "u.json"
            )
            self.assertEqual(
                accept_mgr.evaluate(
                    "apply_patch", {"patch": mixed_patch}, require_approval=APPROVAL_REQUIRED_TOOLS
                ).effect,
                PermissionEffect.ALLOW,
            )

            plan_mgr = load_permissions(
                workspace_dir=root, cli_mode="plan", user_settings_path=root / "u.json"
            )
            self.assertEqual(
                plan_mgr.evaluate(
                    "apply_patch", {"patch": single_docs}, require_approval=APPROVAL_REQUIRED_TOOLS
                ).effect,
                PermissionEffect.DENY,
            )

            scoped_mgr = load_permissions(
                workspace_dir=root,
                cli_allow=["apply_patch(docs/**)"],
                cli_deny=["apply_patch(src/secret.py)"],
                user_settings_path=root / "u.json",
            )
            self.assertEqual(
                scoped_mgr.evaluate(
                    "apply_patch", {"patch": multi_docs}, require_approval=APPROVAL_REQUIRED_TOOLS
                ).effect,
                PermissionEffect.ALLOW,
            )
            # Fail-closed: mixed patch touching src/secret.py is denied, and allow(docs/**) never covers src/other.py
            self.assertEqual(
                scoped_mgr.evaluate(
                    "apply_patch", {"patch": mixed_patch}, require_approval=APPROVAL_REQUIRED_TOOLS
                ).effect,
                PermissionEffect.DENY,
            )
            mixed_other = (
                "--- a/docs/a.md\n+++ b/docs/a.md\n@@ -1 +1 @@\n-a\n+b\n"
                "--- a/src/other.py\n+++ b/src/other.py\n@@ -1 +1 @@\n-x\n+y\n"
            )
            self.assertEqual(
                scoped_mgr.evaluate(
                    "apply_patch", {"patch": mixed_other}, require_approval=APPROVAL_REQUIRED_TOOLS
                ).effect,
                PermissionEffect.ASK,
            )

            self.assertEqual(
                suggest_permission_rule("apply_patch", {"patch": single_docs}, workspace_dir=root),
                "apply_patch(docs/a.md)",
            )
            self.assertEqual(
                suggest_permission_rule("apply_patch", {"patch": multi_docs}, workspace_dir=root),
                "apply_patch",
            )


if __name__ == "__main__":
    unittest.main()
