from __future__ import annotations

import contextlib
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import main
from providers.base import ModelResponse
from providers.env import load_runtime_env, reset_runtime_env_state
from session import resolve_default_sessions_dir


class _FakeProvider:
    model = "fake-model"

    async def complete(self, messages: list[dict[str, object]], tools: list[dict[str, object]]) -> ModelResponse:
        del messages, tools
        return ModelResponse(content="resposta offline", cost=0.0)


class TestRuntimeEnvLoading(unittest.TestCase):
    def tearDown(self) -> None:
        reset_runtime_env_state()

    def test_precedence_and_isolation_from_cwd_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cwd_dir = root / "external_project"
            home_dir = root / "home"
            repo_dir = root / "repo"
            cwd_dir.mkdir()
            (home_dir / ".myhns").mkdir(parents=True)
            repo_dir.mkdir()

            (cwd_dir / ".env").write_text(
                "TEST_ENV_KEY=from_cwd_forbidden\nONLY_IN_CWD=forbidden\n",
                encoding="utf-8",
            )
            (repo_dir / ".env").write_text(
                "TEST_ENV_KEY=from_repo\nREPO_ONLY=repo_val\n",
                encoding="utf-8",
            )
            (home_dir / ".myhns" / ".env").write_text(
                "TEST_ENV_KEY=from_home\nHOME_ONLY=home_val\n",
                encoding="utf-8",
            )
            explicit_env = root / "custom.env"
            explicit_env.write_text(
                "TEST_ENV_KEY=from_explicit\nEXPLICIT_ONLY=explicit_val\n",
                encoding="utf-8",
            )

            old_cwd = pathlib.Path.cwd()
            try:
                os.chdir(cwd_dir)
                with mock.patch.dict(os.environ, {"TEST_ENV_KEY": "from_shell"}, clear=True):
                    loaded = load_runtime_env(
                        env_file=explicit_env,
                        home_dir=home_dir,
                        repo_root=repo_dir,
                    )
                    self.assertEqual(
                        loaded,
                        [
                            explicit_env.resolve(),
                            (home_dir / ".myhns" / ".env").resolve(),
                            (repo_dir / ".env").resolve(),
                        ],
                    )
                    self.assertEqual(os.environ["TEST_ENV_KEY"], "from_shell")
                    self.assertEqual(os.environ["EXPLICIT_ONLY"], "explicit_val")
                    self.assertEqual(os.environ["HOME_ONLY"], "home_val")
                    self.assertEqual(os.environ["REPO_ONLY"], "repo_val")
                    self.assertNotIn("ONLY_IN_CWD", os.environ)
            finally:
                os.chdir(old_cwd)

    def test_missing_explicit_env_file_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = pathlib.Path(td) / "missing.env"
            with self.assertRaises(FileNotFoundError):
                load_runtime_env(env_file=missing)


class TestDefaultSessionsDir(unittest.TestCase):
    def test_resolves_per_workspace_out_of_repo_path_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            home_dir = root / "home"
            ws_a = root / "My Repo!"
            ws_b = root / "other_dir"
            ws_a.mkdir()
            ws_b.mkdir()

            with mock.patch.dict(os.environ, {}, clear=True):
                path_a = resolve_default_sessions_dir(ws_a, home_dir=home_dir)
                path_b = resolve_default_sessions_dir(ws_b, home_dir=home_dir)

                self.assertEqual(path_a.parent, (home_dir / ".myhns" / "sessions").resolve())
                self.assertTrue(path_a.name.startswith("my-repo-"))
                self.assertEqual(len(path_a.name.rsplit("-", 1)[1]), 8)
                self.assertNotEqual(path_a, path_b)
                self.assertFalse(path_a.is_relative_to(ws_a.resolve()))

            custom_sessions = root / "custom_sessions"
            with mock.patch.dict(os.environ, {"MYHNS_SESSIONS_DIR": str(custom_sessions)}, clear=True):
                overridden = resolve_default_sessions_dir(ws_a, home_dir=home_dir)
                self.assertEqual(overridden, custom_sessions.resolve())


class TestCliEntrypointAndWorkspaceIntegration(unittest.TestCase):
    def tearDown(self) -> None:
        reset_runtime_env_state()

    def test_cli_help_version_and_invalid_arguments(self) -> None:
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf):
            self.assertEqual(main.cli(["--help"]), 0)
        self.assertIn("--cwd", help_buf.getvalue())

        ver_buf = io.StringIO()
        with contextlib.redirect_stdout(ver_buf):
            self.assertEqual(main.cli(["--version"]), 0)
        self.assertIn("myhns ", ver_buf.getvalue())

        with tempfile.TemporaryDirectory() as td:
            missing_dir = pathlib.Path(td) / "does_not_exist"
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code = main.cli(["-C", str(missing_dir)])
            self.assertEqual(code, 1)
            self.assertIn("-C/--cwd", stderr_buf.getvalue())

            missing_env = pathlib.Path(td) / "missing.env"
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                code_env = main.cli(["--env-file", str(missing_env)])
            self.assertEqual(code_env, 1)
            self.assertIn("ambiente", stderr_buf.getvalue().lower())

    def test_cli_handles_provider_error_with_actionable_guidance(self) -> None:
        stderr_buf = io.StringIO()
        with mock.patch("main.get_provider", side_effect=RuntimeError("API key missing")):
            with contextlib.redirect_stderr(stderr_buf):
                code = main.cli([])
        self.assertEqual(code, 1)
        self.assertIn("~/.myhns/.env", stderr_buf.getvalue())

    def test_cli_external_git_and_nongit_workspaces_keep_repo_clean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            git_ws = root / "git_proj"
            git_ws.mkdir()
            subprocess.run(["git", "init"], cwd=git_ws, capture_output=True, check=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=git_ws, capture_output=True, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=git_ws, capture_output=True, check=True)
            (git_ws / "AGENTS.md").write_text("REGRA_GIT_WS: use pytest", encoding="utf-8")
            (git_ws / ".env").write_text("GEMINI_API_KEY=wrong_external_key\n", encoding="utf-8")
            subprocess.run(["git", "add", "AGENTS.md", ".env"], cwd=git_ws, capture_output=True, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=git_ws, capture_output=True, check=True)

            nongit_ws = root / "plain_proj"
            nongit_ws.mkdir()
            (nongit_ws / "AGENTS.md").write_text("REGRA_NONGIT_WS: apenas leitura", encoding="utf-8")

            sessions_root = root / "out_of_repo_sessions"
            captured_agents: list[object] = []
            original_agent_cls = main.Agent

            def capture_agent(*args: object, **kwargs: object) -> object:
                inst = original_agent_cls(*args, **kwargs)
                captured_agents.append(inst)
                return inst

            fake_home = root / "home"
            fake_home.mkdir()
            env_patch = {
                "MYHNS_SESSIONS_DIR": str(sessions_root),
                "GEMINI_API_KEY": "valid_shell_key",
                "HOME": str(fake_home),
                "USERPROFILE": str(fake_home),
            }
            with mock.patch.dict(os.environ, env_patch, clear=True):
                with (
                    mock.patch("main.get_provider", return_value=_FakeProvider()),
                    mock.patch("main.Agent", side_effect=capture_agent),
                    mock.patch("builtins.input", side_effect=["olá", "exit"]),
                ):
                    stdout_git = io.StringIO()
                    with contextlib.redirect_stdout(stdout_git):
                        exit_git = main.cli(["-C", str(git_ws)])
                    self.assertEqual(os.environ.get("GEMINI_API_KEY"), "valid_shell_key")

            self.assertEqual(exit_git, 0)
            banner_git = stdout_git.getvalue()
            self.assertIn(str(git_ws.resolve()), banner_git)
            self.assertIn("Checkpoint Git: ativo", banner_git)
            git_status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=git_ws,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(git_status.stdout.strip(), "")
            self.assertFalse((git_ws / ".sessions").exists())
            self.assertTrue(any(sessions_root.glob("*.json")))

            git_agent = captured_agents[0]
            self.assertIn("REGRA_GIT_WS", getattr(git_agent, "instructions", "") or "")
            self.assertEqual(pathlib.Path(getattr(git_agent, "workspace_dir")), git_ws.resolve())
            sandbox = next(g for g in getattr(git_agent, "guardrails") if getattr(g, "name", "") == "path_sandboxing")
            self.assertEqual(sandbox.root_dir, git_ws.resolve())

            with mock.patch.dict(os.environ, env_patch, clear=True):
                with (
                    mock.patch("main.get_provider", return_value=_FakeProvider()),
                    mock.patch("main.Agent", side_effect=capture_agent),
                    mock.patch("builtins.input", side_effect=["exit"]),
                ):
                    stdout_plain = io.StringIO()
                    with contextlib.redirect_stdout(stdout_plain):
                        exit_plain = main.cli(["-C", str(nongit_ws)])

            self.assertEqual(exit_plain, 0)
            banner_plain = stdout_plain.getvalue()
            self.assertIn("Checkpoint Git: indisponível (diretório não-Git)", banner_plain)
            plain_agent = captured_agents[1]
            self.assertIn("REGRA_NONGIT_WS", getattr(plain_agent, "instructions", "") or "")

    def test_runtime_module_packaged_and_lazy_loaded(self) -> None:
        pyproject_text = (pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn('"runtime"', pyproject_text)

        repo_root = pathlib.Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import contextlib, io, sys, main\n"
                    "buf = io.StringIO()\n"
                    "with contextlib.redirect_stdout(buf):\n"
                    "    code = main.cli(['--version'])\n"
                    "assert code == 0\n"
                    "assert 'runtime' not in sys.modules and 'agent' not in sys.modules\n"
                ),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_sibling_module_loader_resolves_transitive_imports_outside_repo(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        main_file = repo_root / "main.py"
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import importlib.util, pathlib, sys\n"
                        f"main_path = pathlib.Path({str(main_file)!r})\n"
                        "sys.meta_path = [f for f in sys.meta_path if 'my_harness' not in repr(f)]\n"
                        "sys.path = [p for p in sys.path if pathlib.Path(p or '.').resolve() != main_path.parent]\n"
                        "spec = importlib.util.spec_from_file_location('main', main_path)\n"
                        "mod = importlib.util.module_from_spec(spec)\n"
                        "sys.modules['main'] = mod\n"
                        "sys.path.insert(0, str(main_path.parent))\n"
                        "spec.loader.exec_module(mod)\n"
                        "sys.path.remove(str(main_path.parent))\n"
                        "for name in ('runtime', 'permissions', 'agent'):\n"
                        "    sys.modules.pop(name, None)\n"
                        "rt = mod._load_sibling_module('runtime')\n"
                        "assert hasattr(rt, 'bootstrap_runtime')\n"
                        "assert 'permissions' in sys.modules\n"
                    ),
                ],
                cwd=td,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
