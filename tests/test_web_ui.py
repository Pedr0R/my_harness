from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
import io
import json
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

import httpx
import uvicorn

import main
from providers.base import ModelResponse, StreamChunk, ToolCall
from runtime import RuntimeOptions
import web_ui


class _ScriptedStreamingProvider:
    def __init__(
        self,
        turns: list[list[StreamChunk]],
        *,
        model: str = "scripted-model",
    ) -> None:
        self.model = model
        self._turns = [list(chunks) for chunks in turns]
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        del tools
        self.seen_messages.append(list(messages))
        chunks = self._turns.pop(0)
        for chunk in reversed(chunks):
            if chunk.response is not None:
                return chunk.response
        return ModelResponse(content="", cost=0.0)

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[StreamChunk]:
        del tools
        self.seen_messages.append(list(messages))
        chunks = self._turns.pop(0)
        for chunk in chunks:
            await asyncio.sleep(0)
            yield chunk


class _NamedProvider:
    def __init__(self, provider_label: str, model: str, reply_prefix: str = "reply") -> None:
        self.provider_label = provider_label
        self.model = model
        self._reply_prefix = reply_prefix
        self.calls = 0

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        del messages, tools
        self.calls += 1
        return ModelResponse(content=f"{self._reply_prefix}:{self.provider_label}:{self.model}", cost=0.02)


async def _iter_sse_events(response: httpx.Response) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    event_name = "message"
    data_lines: list[str] = []
    async for raw_line in response.aiter_lines():
        if raw_line == "":
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                yield event_name, payload
                event_name = "message"
                data_lines = []
            continue
        if raw_line.startswith("event:"):
            event_name = raw_line[len("event:") :].strip()
        elif raw_line.startswith("data:"):
            data_lines.append(raw_line[len("data:") :].strip())
    if data_lines:
        yield event_name, json.loads("\n".join(data_lines))


class _NoSignalServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        pass


@contextlib.asynccontextmanager
async def _live_uvicorn_client(app: Any) -> AsyncIterator[httpx.AsyncClient]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    sock.setblocking(False)
    port = sock.getsockname()[1]

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        lifespan="off",
    )
    server = _NoSignalServer(config)
    server_task = asyncio.create_task(server.serve(sockets=[sock]))

    try:
        for _ in range(200):
            if server.started:
                break
            if server_task.done():
                server_task.result()
            await asyncio.sleep(0.01)
        if not server.started:
            raise RuntimeError("Servidor Uvicorn de teste não iniciou a tempo.")

        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout=15.0,
            trust_env=False,
        ) as client:
            yield client
    finally:
        server.should_exit = True
        with contextlib.suppress(Exception):
            await asyncio.wait_for(server_task, timeout=5.0)
        sock.close()


def _make_controller(
    root: pathlib.Path,
    *,
    provider: Any = None,
    provider_factory: Any = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    disabled_guardrails: list[str] | None = None,
    checkpointing: bool = False,
    auto_approve: bool = False,
    theme: str | None = None,
    workspace_dir: pathlib.Path | None = None,
) -> web_ui.WebRuntimeController:
    ws = workspace_dir if workspace_dir is not None else (root / "workspace")
    ws.mkdir(parents=True, exist_ok=True)
    sessions_dir = root / "sessions"
    config_path = root / ".myhns" / "config.json"
    options = RuntimeOptions(
        workspace_dir=ws,
        sessions_dir=sessions_dir,
        provider=provider,
        provider_name=provider_name,
        model_name=model_name,
        disabled_guardrails=disabled_guardrails,
        checkpointing=checkpointing,
        auto_approve=auto_approve,
        user_settings_path=root / "isolated_user_settings.json",
        project_settings_path=root / "isolated_project_settings.json",
    )
    return web_ui.WebRuntimeController(
        options,
        theme=theme,
        config_path=config_path,
        provider_factory=provider_factory,
    )


class TestWebUiDecouplingAndCli(unittest.TestCase):
    def test_importing_web_ui_does_not_import_terminal_ui(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, web_ui; assert 'ui' not in sys.modules",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_main_cli_lazy_loading_does_not_import_web_ui_for_non_web_commands(self) -> None:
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
                    "assert 'web_ui' not in sys.modules\n"
                    "assert 'fastapi' not in sys.modules\n"
                ),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_main_cli_dispatches_web_subcommand_help_and_invalid_port(self) -> None:
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf):
            help_code = main.cli(["web", "--help"])
        self.assertEqual(help_code, 0)
        self.assertIn("--port", help_buf.getvalue())
        self.assertIn("--host", help_buf.getvalue())

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            bad_port_code = main.cli(["web", "--port", "99999"])
        self.assertEqual(bad_port_code, 1)
        self.assertIn("99999", err_buf.getvalue())

    def test_main_cli_reports_install_hint_when_web_extra_missing(self) -> None:
        for dep in ("fastapi", "uvicorn"):
            err_buf = io.StringIO()
            missing_exc = ModuleNotFoundError(f"No module named {dep!r}", name=dep)
            with mock.patch("main._load_sibling_module", side_effect=missing_exc):
                with contextlib.redirect_stderr(err_buf):
                    code = main.cli(["web"])
            self.assertEqual(code, 1)
            self.assertIn('pip install "my-harness[web]"', err_buf.getvalue())
            self.assertIn(dep, err_buf.getvalue())


class TestBuildToolPreview(unittest.TestCase):
    def test_bash_apply_patch_search_replace_and_read_file_previews(self) -> None:
        bash_preview = web_ui.build_tool_preview("bash", {"cmd": "pytest -q"})
        self.assertEqual(bash_preview.kind, "command")
        self.assertEqual(bash_preview.text, "pytest -q")

        patch_body = "*** Begin Patch\n*** Update File: a.py\n-old\n+new\n*** End Patch"
        patch_preview = web_ui.build_tool_preview("apply_patch", {"patch": patch_body})
        self.assertEqual(patch_preview.kind, "diff")
        self.assertEqual(patch_preview.text, patch_body)

        sr_preview = web_ui.build_tool_preview(
            "search_replace",
            {"path": "src/app.py", "old_string": "x = 1\ny = 2\n", "new_string": "x = 10\ny = 2\n"},
        )
        self.assertEqual(sr_preview.kind, "diff")
        self.assertIn("--- a/src/app.py", sr_preview.text)
        self.assertIn("+++ b/src/app.py", sr_preview.text)
        self.assertIn("-x = 1", sr_preview.text)
        self.assertIn("+x = 10", sr_preview.text)

        read_preview = web_ui.build_tool_preview("read_file", {"path": "README.md", "start_line": 1})
        self.assertEqual(read_preview.kind, "json")
        parsed = json.loads(read_preview.text)
        self.assertEqual(parsed, {"path": "README.md", "start_line": 1})

    def test_write_file_preview_new_existing_and_sensitive_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td)

            new_preview = web_ui.build_tool_preview(
                "write_file",
                {"path": "hello.txt", "content": "linha 1\nlinha 2\n"},
                workspace_dir=ws,
            )
            self.assertEqual(new_preview.kind, "diff")
            self.assertIn("--- /dev/null", new_preview.text)
            self.assertIn("+++ b/hello.txt", new_preview.text)
            self.assertIn("+linha 1", new_preview.text)
            self.assertIn("+linha 2", new_preview.text)

            existing = ws / "existing.txt"
            existing.write_text("antes\nigualmente\n", encoding="utf-8")
            overwrite_preview = web_ui.build_tool_preview(
                "write_file",
                {"path": "existing.txt", "content": "depois\nigualmente\n"},
                workspace_dir=ws,
            )
            self.assertEqual(overwrite_preview.kind, "diff")
            self.assertIn("--- a/existing.txt", overwrite_preview.text)
            self.assertIn("+++ b/existing.txt", overwrite_preview.text)
            self.assertIn("-antes", overwrite_preview.text)
            self.assertIn("+depois", overwrite_preview.text)

            secret_env = ws / ".env"
            secret_env.write_text("SECRET_API_KEY=do_not_leak_999\n", encoding="utf-8")
            env_preview = web_ui.build_tool_preview(
                "write_file",
                {"path": ".env", "content": "PUBLIC_FLAG=1\n"},
                workspace_dir=ws,
            )
            self.assertEqual(env_preview.kind, "diff")
            self.assertIn("--- /dev/null", env_preview.text)
            self.assertNotIn("SECRET_API_KEY", env_preview.text)
            self.assertNotIn("do_not_leak_999", env_preview.text)
            self.assertIn("+PUBLIC_FLAG=1", env_preview.text)


class TestWebApiRoutesAndSettings(unittest.TestCase):
    def test_static_assets_html_path_traversal_and_missing_file(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                controller = _make_controller(root, provider=_NamedProvider("fake", "m1"))
                app = web_ui.create_app(controller)
                async with _live_uvicorn_client(app) as client:
                    index_res = await client.get("/")
                    self.assertEqual(index_res.status_code, 200)
                    self.assertIn("<html", index_res.text.lower())

                    asset_refs = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index_res.text)
                    self.assertTrue(any(ref.endswith(".js") for ref in asset_refs), msg=index_res.text)
                    self.assertTrue(any(ref.endswith(".css") for ref in asset_refs), msg=index_res.text)
                    for ref in asset_refs:
                        asset_res = await client.get(ref)
                        self.assertEqual(asset_res.status_code, 200, msg=ref)
                        self.assertTrue(len(asset_res.text) > 0, msg=ref)

                    traversal_res = await client.get("/static/..%2Fmain.py")
                    self.assertEqual(traversal_res.status_code, 400)

                    asset_traversal_res = await client.get("/assets/..%2F..%2Fmain.py")
                    self.assertEqual(asset_traversal_res.status_code, 400)

                    backslash_res = await client.get("/static/..\\main.py")
                    self.assertEqual(backslash_res.status_code, 400)

                    missing_res = await client.get("/static/nonexistent-asset.js")
                    self.assertEqual(missing_res.status_code, 404)

                    missing_asset_res = await client.get("/assets/nonexistent-bundle.js")
                    self.assertEqual(missing_asset_res.status_code, 404)

        asyncio.run(_run())

    def test_api_state_contract_and_guardrail_counts(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                ctrl_full = _make_controller(root / "full", provider=_NamedProvider("gemini", "gemini-2.5-flash"))
                async with _live_uvicorn_client(web_ui.create_app(ctrl_full)) as client:
                    res = await client.get("/api/state")
                    self.assertEqual(res.status_code, 200)
                    state = res.json()

                for key in (
                    "version",
                    "phase",
                    "theme",
                    "workspace",
                    "provider",
                    "checkpoint",
                    "guardrails",
                    "permissions",
                    "metrics",
                    "session",
                    "sessions",
                    "pending_approval",
                ):
                    self.assertIn(key, state)

                self.assertEqual(state["phase"], "idle")
                self.assertEqual(state["workspace"], str((root / "full" / "workspace").resolve()))
                self.assertEqual(state["guardrails"]["active"], 4)
                self.assertEqual(state["guardrails"]["total"], 4)
                self.assertTrue(all(state["guardrails"]["details"].values()))
                self.assertIsNone(state["pending_approval"])
                self.assertEqual(state["permissions"]["mode"], "default")
                self.assertFalse(state["permissions"]["auto_approve"])
                self.assertIn("available_providers", state["provider"])

                ctrl_partial = _make_controller(
                    root / "partial",
                    provider=_NamedProvider("openai", "gpt-4o"),
                    disabled_guardrails=["loop_detection", "command_safety"],
                )
                async with _live_uvicorn_client(web_ui.create_app(ctrl_partial)) as client:
                    res = await client.get("/api/state")
                    self.assertEqual(res.status_code, 200)
                    partial_state = res.json()

                self.assertEqual(partial_state["guardrails"]["active"], 2)
                self.assertEqual(partial_state["guardrails"]["total"], 4)
                self.assertFalse(partial_state["guardrails"]["details"]["loop_detection"])
                self.assertFalse(partial_state["guardrails"]["details"]["command_safety"])
                self.assertTrue(partial_state["guardrails"]["details"]["path_sandboxing"])
                self.assertTrue(partial_state["guardrails"]["details"]["secrets_redaction"])

        asyncio.run(_run())

    def test_theme_persistence_preserves_unrelated_keys_and_rejects_invalid_theme(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                config_path = root / ".myhns" / "config.json"
                config_path.parent.mkdir(parents=True, exist_ok=True)
                config_path.write_text(
                    json.dumps({"unrelated_setting": "keep_me", "nested": {"count": 7}}),
                    encoding="utf-8",
                )

                controller = _make_controller(root, provider=_NamedProvider("fake", "m1"))
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    for theme_name in ("light", "colorblind", "dark"):
                        res = await client.post("/api/settings/theme", json={"theme": theme_name})
                        self.assertEqual(res.status_code, 200)
                        body = res.json()
                        self.assertTrue(body["ok"])
                        self.assertEqual(body["theme"], theme_name)
                        self.assertTrue(body["persisted"])

                        persisted = json.loads(config_path.read_text(encoding="utf-8"))
                        self.assertEqual(persisted["theme"], theme_name)
                        self.assertEqual(persisted["unrelated_setting"], "keep_me")
                        self.assertEqual(persisted["nested"], {"count": 7})

                    await client.post("/api/settings/theme", json={"theme": "colorblind"})
                    bad_res = await client.post("/api/settings/theme", json={"theme": "neon-rainbow"})
                    self.assertEqual(bad_res.status_code, 400)

                    state = (await client.get("/api/state")).json()
                    self.assertEqual(state["theme"], "colorblind")
                    persisted_after = json.loads(config_path.read_text(encoding="utf-8"))
                    self.assertEqual(persisted_after["theme"], "colorblind")

                reloaded = _make_controller(root, provider=_NamedProvider("fake", "m1"))
                self.assertEqual(reloaded.snapshot()["theme"], "colorblind")

        asyncio.run(_run())

    def test_auto_approve_toggle_syncs_agent_and_permission_mode(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                controller = _make_controller(root, provider=_NamedProvider("fake", "m1"), auto_approve=False)
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    on_res = await client.post("/api/settings/auto-approve", json={"enabled": True})
                    self.assertEqual(on_res.status_code, 200)
                    on_body = on_res.json()
                    self.assertTrue(on_body["ok"])
                    self.assertTrue(on_body["state"]["permissions"]["auto_approve"])
                    self.assertEqual(on_body["state"]["permissions"]["mode"], "auto")
                    self.assertTrue(controller.agent.auto_approve)

                    off_res = await client.post("/api/settings/auto-approve", json={"enabled": False})
                    self.assertEqual(off_res.status_code, 200)
                    off_body = off_res.json()
                    self.assertTrue(off_body["ok"])
                    self.assertFalse(off_body["state"]["permissions"]["auto_approve"])
                    self.assertEqual(off_body["state"]["permissions"]["mode"], "default")
                    self.assertFalse(controller.agent.auto_approve)

        asyncio.run(_run())

    def test_provider_switching_updates_on_success_and_preserves_on_failure(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)

                def fake_factory(name: str, **kwargs: Any) -> _NamedProvider:
                    if name == "broken":
                        raise RuntimeError("API key ausente para broken")
                    model = str(kwargs.get("model") or f"{name}-default")
                    return _NamedProvider(name, model)

                controller = _make_controller(
                    root,
                    provider_name="gemini",
                    model_name="gemini-start",
                    provider_factory=fake_factory,
                )
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    switch_res = await client.post(
                        "/api/settings/provider",
                        json={"provider": "openai", "model": "gpt-test-mini"},
                    )
                    self.assertEqual(switch_res.status_code, 200)
                    switched = switch_res.json()
                    self.assertTrue(switched["ok"])
                    self.assertEqual(switched["state"]["provider"]["name"], "openai")
                    self.assertEqual(switched["state"]["provider"]["model"], "gpt-test-mini")

                    events: list[tuple[str, dict[str, Any]]] = []
                    async with client.stream("POST", "/api/chat/stream", json={"message": "ping"}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        async for ev in _iter_sse_events(resp):
                            events.append(ev)
                    final_events = [data for name, data in events if name == "final"]
                    self.assertEqual(len(final_events), 1)
                    self.assertEqual(final_events[0]["text"], "reply:openai:gpt-test-mini")

                    fail_res = await client.post(
                        "/api/settings/provider",
                        json={"provider": "broken", "model": "bad-model"},
                    )
                    self.assertEqual(fail_res.status_code, 400)

                    state = (await client.get("/api/state")).json()
                    self.assertEqual(state["provider"]["name"], "openai")
                    self.assertEqual(state["provider"]["model"], "gpt-test-mini")

        asyncio.run(_run())

    def test_health_endpoint_and_workspace_switching(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                ws_one = root / "ws_one"
                ws_two = root / "ws_two"
                ws_one.mkdir()
                ws_two.mkdir()

                controller = _make_controller(root, workspace_dir=ws_one, provider=_NamedProvider("gemini", "g1"))
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    health_res = await client.get("/api/health")
                    self.assertEqual(health_res.status_code, 200)
                    health = health_res.json()
                    self.assertTrue(health["ok"])
                    self.assertEqual(health["phase"], "idle")

                    switch_res = await client.post(
                        "/api/settings/workspace",
                        json={"workspace": str(ws_two)},
                    )
                    self.assertEqual(switch_res.status_code, 200)
                    switched = switch_res.json()
                    self.assertTrue(switched["ok"])
                    self.assertEqual(switched["state"]["workspace"], str(ws_two.resolve()))

                    bad_res = await client.post(
                        "/api/settings/workspace",
                        json={"workspace": str(root / "does_not_exist")},
                    )
                    self.assertEqual(bad_res.status_code, 400)

                    state = (await client.get("/api/state")).json()
                    self.assertEqual(state["workspace"], str(ws_two.resolve()))

        asyncio.run(_run())

    def test_workspace_tree_excludes_sensitive_and_ignored_and_state_exposes_tools_and_branch(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                repo = root / "tree_repo"
                repo.mkdir()
                subprocess.run(["git", "init"], cwd=repo, capture_output=True, check=True)
                subprocess.run(
                    ["git", "checkout", "-b", "feat/workbench"],
                    cwd=repo,
                    capture_output=True,
                    check=True,
                )
                (repo / ".env").write_text("SECRET_KEY=do_not_expose\n", encoding="utf-8")
                (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
                src_dir = repo / "src"
                src_dir.mkdir()
                (src_dir / "app.py").write_text("print('ok')\n", encoding="utf-8")
                pycache_dir = repo / "__pycache__"
                pycache_dir.mkdir()
                (pycache_dir / "app.cpython-312.pyc").write_bytes(b"pyc")

                controller = _make_controller(root, workspace_dir=repo, provider=_NamedProvider("gemini", "g1"))
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    tree_res = await client.get("/api/workspace/tree")
                    self.assertEqual(tree_res.status_code, 200)
                    tree = tree_res.json()
                    self.assertEqual(tree["root_name"], "tree_repo")
                    self.assertEqual(tree["workspace"], str(repo.resolve()))

                    top_names = [entry["name"] for entry in tree["entries"]]
                    self.assertIn("src", top_names)
                    self.assertIn("README.md", top_names)
                    self.assertNotIn(".git", top_names)
                    self.assertNotIn(".env", top_names)
                    self.assertNotIn("__pycache__", top_names)

                    src_entry = next(entry for entry in tree["entries"] if entry["name"] == "src")
                    self.assertEqual(src_entry["kind"], "dir")
                    self.assertEqual(src_entry["path"], "src")
                    self.assertEqual(
                        src_entry["children"],
                        [{"name": "app.py", "path": "src/app.py", "kind": "file", "children": []}],
                    )

                    state = (await client.get("/api/state")).json()
                    self.assertEqual(state["checkpoint"]["git_branch"], "feat/workbench")
                    self.assertIsInstance(state["tools"], list)
                    self.assertEqual(state["tools"], sorted(state["tools"]))
                    self.assertIn("read_file", state["tools"])
                    self.assertIn("bash", state["tools"])

        asyncio.run(_run())


class TestWebStreamingHitlSessionsAndUndo(unittest.TestCase):
    def test_streaming_tokens_and_read_tool_end_to_end(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                ws = root / "workspace"
                ws.mkdir()
                (ws / "sample.txt").write_text("conteudo-verificado-42\n", encoding="utf-8")

                call = ToolCall(id="call_read_1", name="read_file", args={"path": "sample.txt"})
                provider = _ScriptedStreamingProvider(
                    [
                        [
                            StreamChunk(text_delta="Vou ler "),
                            StreamChunk(text_delta="o arquivo."),
                            StreamChunk(
                                response=ModelResponse(
                                    content="Vou ler o arquivo.",
                                    tool_calls=[call],
                                    cost=0.01,
                                )
                            ),
                        ],
                        [
                            StreamChunk(text_delta="Valor: "),
                            StreamChunk(text_delta="42."),
                            StreamChunk(response=ModelResponse(content="Valor: 42.", cost=0.02)),
                        ],
                    ]
                )
                controller = _make_controller(root, workspace_dir=ws, provider=provider, auto_approve=False)
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    events: list[tuple[str, dict[str, Any]]] = []
                    async with client.stream("POST", "/api/chat/stream", json={"message": "leia sample.txt"}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
                        async for ev in _iter_sse_events(resp):
                            events.append(ev)

                names = [name for name, _ in events]
                self.assertIn("status", names)
                self.assertIn("token", names)
                self.assertIn("tool_start", names)
                self.assertIn("tool_end", names)
                self.assertIn("final", names)
                self.assertEqual(names[-1], "done")
                self.assertNotIn("approval_required", names)

                token_text = "".join(data["text"] for name, data in events if name == "token")
                self.assertIn("Vou ler o arquivo.", token_text)
                self.assertIn("Valor: 42.", token_text)

                tool_start = next(data for name, data in events if name == "tool_start")
                self.assertEqual(tool_start["tool_name"], "read_file")
                self.assertEqual(tool_start["preview_kind"], "json")

                tool_end = next(data for name, data in events if name == "tool_end")
                self.assertFalse(tool_end["failed"])
                self.assertIn("conteudo-verificado-42", tool_end["tool_output"])
                self.assertIsInstance(tool_end["duration_ms"], int)
                self.assertGreaterEqual(tool_end["duration_ms"], 0)

                done_state = events[-1][1]["state"]
                self.assertEqual(done_state["phase"], "idle")
                self.assertEqual(done_state["metrics"]["interactions"], 1)
                self.assertAlmostEqual(done_state["metrics"]["cost"], 0.03, places=5)
                agent_entry = done_state["session"]["history"][-1]
                self.assertIsInstance(agent_entry["tool_calls"][0]["duration_ms"], int)
                self.assertGreaterEqual(agent_entry["tool_calls"][0]["duration_ms"], 0)

        asyncio.run(_run())

    def test_hitl_approve_bash_and_busy_guard_409_while_awaiting_approval(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                ws = root / "workspace"
                ws.mkdir()
                bash_cmd = f'"{sys.executable}" -c "print(\'hitl_approved_ok\')"'
                provider = _ScriptedStreamingProvider(
                    [
                        [
                            StreamChunk(
                                response=ModelResponse(
                                    content="",
                                    tool_calls=[ToolCall(id="call_bash_1", name="bash", args={"cmd": bash_cmd})],
                                    cost=0.01,
                                )
                            )
                        ],
                        [
                            StreamChunk(text_delta="Comando concluído."),
                            StreamChunk(response=ModelResponse(content="Comando concluído.", cost=0.01)),
                        ],
                    ]
                )
                controller = _make_controller(root, workspace_dir=ws, provider=provider, auto_approve=False)
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    events: list[tuple[str, dict[str, Any]]] = []
                    busy_statuses: dict[str, int] = {}
                    awaiting_snapshot: dict[str, Any] = {}

                    async with client.stream("POST", "/api/chat/stream", json={"message": "rode echo"}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        async for name, data in _iter_sse_events(resp):
                            events.append((name, data))
                            if name == "approval_required":
                                self.assertEqual(data["tool_name"], "bash")
                                self.assertEqual(data["preview_kind"], "command")
                                self.assertEqual(data["preview_text"], bash_cmd)

                                awaiting_snapshot = (await client.get("/api/state")).json()
                                busy_statuses["chat"] = (
                                    await client.post("/api/chat/stream", json={"message": "concorrente"})
                                ).status_code
                                busy_statuses["new_session"] = (await client.post("/api/sessions/new")).status_code
                                busy_statuses["select_session"] = (
                                    await client.post(f"/api/sessions/{controller.session_id}/select")
                                ).status_code
                                busy_statuses["provider"] = (
                                    await client.post("/api/settings/provider", json={"provider": "openai"})
                                ).status_code
                                busy_statuses["undo"] = (await client.post("/api/undo")).status_code

                                missing_approval = await client.post(
                                    "/api/approvals/unknown-id",
                                    json={"action": "approve"},
                                )
                                self.assertEqual(missing_approval.status_code, 404)

                                bad_action = await client.post(
                                    f"/api/approvals/{data['approval_id']}",
                                    json={"action": "invalid_action"},
                                )
                                self.assertEqual(bad_action.status_code, 400)

                                approve_res = await client.post(
                                    f"/api/approvals/{data['approval_id']}",
                                    json={"action": "approve"},
                                )
                                self.assertEqual(approve_res.status_code, 200)
                                self.assertEqual(approve_res.json(), {"ok": True, "action": "approve"})

                self.assertEqual(awaiting_snapshot["phase"], "awaiting_approval")
                self.assertIsNotNone(awaiting_snapshot["pending_approval"])
                self.assertEqual(
                    busy_statuses,
                    {
                        "chat": 409,
                        "new_session": 409,
                        "select_session": 409,
                        "provider": 409,
                        "undo": 409,
                    },
                )

                resolved = next(data for name, data in events if name == "approval_resolved")
                self.assertEqual(resolved["action"], "approve")
                tool_end = next(data for name, data in events if name == "tool_end")
                self.assertFalse(tool_end["failed"])
                self.assertIn("hitl_approved_ok", tool_end["tool_output"])
                self.assertEqual(events[-1][0], "done")
                self.assertEqual(events[-1][1]["state"]["phase"], "idle")

        asyncio.run(_run())

    def test_hitl_reject_write_file_prevents_disk_write(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                ws = root / "workspace"
                ws.mkdir()
                provider = _ScriptedStreamingProvider(
                    [
                        [
                            StreamChunk(
                                response=ModelResponse(
                                    content="",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_w_rej",
                                            name="write_file",
                                            args={"path": "blocked.txt", "content": "nao escrever\n"},
                                        )
                                    ],
                                    cost=0.01,
                                )
                            )
                        ],
                        [
                            StreamChunk(text_delta="Entendido, não escrevi."),
                            StreamChunk(response=ModelResponse(content="Entendido, não escrevi.", cost=0.01)),
                        ],
                    ]
                )
                controller = _make_controller(root, workspace_dir=ws, provider=provider, auto_approve=False)
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    events: list[tuple[str, dict[str, Any]]] = []
                    async with client.stream("POST", "/api/chat/stream", json={"message": "crie blocked.txt"}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        async for name, data in _iter_sse_events(resp):
                            events.append((name, data))
                            if name == "approval_required":
                                self.assertEqual(data["tool_name"], "write_file")
                                self.assertEqual(data["preview_kind"], "diff")
                                self.assertIn("+nao escrever", data["preview_text"])
                                rej_res = await client.post(
                                    f"/api/approvals/{data['approval_id']}",
                                    json={"action": "reject", "reason": "arquivo protegido"},
                                )
                                self.assertEqual(rej_res.status_code, 200)
                                self.assertEqual(rej_res.json(), {"ok": True, "action": "reject"})

                self.assertFalse((ws / "blocked.txt").exists())
                resolved = next(data for name, data in events if name == "approval_resolved")
                self.assertEqual(resolved["action"], "reject")
                self.assertEqual(resolved["reason"], "arquivo protegido")
                tool_end = next(data for name, data in events if name == "tool_end")
                self.assertTrue(tool_end["failed"])
                self.assertIn("arquivo protegido", tool_end["tool_output"])

        asyncio.run(_run())

    def test_hitl_approve_all_skips_subsequent_prompt_and_enables_auto_approve(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                ws = root / "workspace"
                ws.mkdir()
                provider = _ScriptedStreamingProvider(
                    [
                        [
                            StreamChunk(
                                response=ModelResponse(
                                    content="",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_w_1",
                                            name="write_file",
                                            args={"path": "first.txt", "content": "um\n"},
                                        )
                                    ],
                                    cost=0.01,
                                )
                            )
                        ],
                        [
                            StreamChunk(
                                response=ModelResponse(
                                    content="",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_w_2",
                                            name="write_file",
                                            args={"path": "second.txt", "content": "dois\n"},
                                        )
                                    ],
                                    cost=0.01,
                                )
                            )
                        ],
                        [
                            StreamChunk(text_delta="Ambos criados."),
                            StreamChunk(response=ModelResponse(content="Ambos criados.", cost=0.01)),
                        ],
                    ]
                )
                controller = _make_controller(root, workspace_dir=ws, provider=provider, auto_approve=False)
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    events: list[tuple[str, dict[str, Any]]] = []
                    approval_count = 0
                    async with client.stream(
                        "POST",
                        "/api/chat/stream",
                        json={"message": "crie dois arquivos"},
                    ) as resp:
                        self.assertEqual(resp.status_code, 200)
                        async for name, data in _iter_sse_events(resp):
                            events.append((name, data))
                            if name == "approval_required":
                                approval_count += 1
                                res = await client.post(
                                    f"/api/approvals/{data['approval_id']}",
                                    json={"action": "approve_all"},
                                )
                                self.assertEqual(res.status_code, 200)

                    final_state = (await client.get("/api/state")).json()

                self.assertEqual(approval_count, 1)
                self.assertEqual((ws / "first.txt").read_text(encoding="utf-8"), "um\n")
                self.assertEqual((ws / "second.txt").read_text(encoding="utf-8"), "dois\n")
                self.assertTrue(final_state["permissions"]["auto_approve"])
                self.assertEqual(final_state["permissions"]["mode"], "auto")

        asyncio.run(_run())

    def test_session_management_persists_lists_and_restores_history_and_metrics(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                provider = _ScriptedStreamingProvider(
                    [
                        [
                            StreamChunk(text_delta="Resposta sessao A"),
                            StreamChunk(response=ModelResponse(content="Resposta sessao A", cost=0.12)),
                        ],
                        [
                            StreamChunk(text_delta="Resposta sessao B"),
                            StreamChunk(response=ModelResponse(content="Resposta sessao B", cost=0.05)),
                        ],
                    ]
                )
                controller = _make_controller(root, provider=provider, auto_approve=True)
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    state_a0 = (await client.get("/api/state")).json()
                    session_a_id = state_a0["session"]["session_id"]

                    async with client.stream("POST", "/api/chat/stream", json={"message": "oi sessao A"}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        async for _ in _iter_sse_events(resp):
                            pass

                    new_res = await client.post("/api/sessions/new")
                    self.assertEqual(new_res.status_code, 200)
                    state_b0 = new_res.json()
                    session_b_id = state_b0["session"]["session_id"]
                    self.assertNotEqual(session_b_id, session_a_id)
                    self.assertEqual(state_b0["session"]["history"], [])
                    self.assertEqual(state_b0["metrics"]["n_turns"], 0)
                    self.assertAlmostEqual(state_b0["metrics"]["cost"], 0.0)

                    async with client.stream("POST", "/api/chat/stream", json={"message": "oi sessao B"}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        async for _ in _iter_sse_events(resp):
                            pass

                    list_res = await client.get("/api/sessions")
                    self.assertEqual(list_res.status_code, 200)
                    listed = list_res.json()
                    self.assertEqual(listed["active_session_id"], session_b_id)
                    listed_ids = {item["session_id"] for item in listed["sessions"]}
                    self.assertTrue({session_a_id, session_b_id}.issubset(listed_ids))

                    select_res = await client.post(f"/api/sessions/{session_a_id}/select")
                    self.assertEqual(select_res.status_code, 200)
                    restored = select_res.json()
                    self.assertEqual(restored["session"]["session_id"], session_a_id)
                    self.assertEqual(len(restored["session"]["history"]), 2)
                    self.assertEqual(restored["session"]["history"][0]["text"], "oi sessao A")
                    self.assertEqual(restored["session"]["history"][1]["text"], "Resposta sessao A")
                    self.assertEqual(restored["metrics"]["n_turns"], 1)
                    self.assertAlmostEqual(restored["metrics"]["cost"], 0.12, places=5)

                    missing_res = await client.post("/api/sessions/does_not_exist_99/select")
                    self.assertEqual(missing_res.status_code, 404)

        asyncio.run(_run())

    def test_git_checkpoint_and_undo_restores_modified_file_on_disk(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                repo = root / "git_workspace"
                repo.mkdir()
                subprocess.run(["git", "init"], cwd=repo, capture_output=True, check=True)
                subprocess.run(
                    ["git", "config", "user.email", "test@example.com"],
                    cwd=repo,
                    capture_output=True,
                    check=True,
                )
                subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, capture_output=True, check=True)
                tracked = repo / "notes.txt"
                tracked.write_text("versao-original\n", encoding="utf-8")
                subprocess.run(["git", "add", "notes.txt"], cwd=repo, capture_output=True, check=True)
                subprocess.run(["git", "commit", "-m", "init"], cwd=repo, capture_output=True, check=True)

                provider = _ScriptedStreamingProvider(
                    [
                        [
                            StreamChunk(
                                response=ModelResponse(
                                    content="",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_edit_1",
                                            name="write_file",
                                            args={"path": "notes.txt", "content": "versao-alterada\n"},
                                        )
                                    ],
                                    cost=0.01,
                                )
                            )
                        ],
                        [
                            StreamChunk(text_delta="Arquivo atualizado."),
                            StreamChunk(response=ModelResponse(content="Arquivo atualizado.", cost=0.01)),
                        ],
                    ]
                )
                controller = _make_controller(
                    root,
                    workspace_dir=repo,
                    provider=provider,
                    checkpointing=True,
                    auto_approve=True,
                )
                async with _live_uvicorn_client(web_ui.create_app(controller)) as client:
                    async with client.stream("POST", "/api/chat/stream", json={"message": "altere notes.txt"}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        async for _ in _iter_sse_events(resp):
                            pass

                    self.assertEqual(tracked.read_text(encoding="utf-8"), "versao-alterada\n")
                    state_before_undo = (await client.get("/api/state")).json()
                    self.assertEqual(state_before_undo["checkpoint"]["status"], "ativo")
                    self.assertGreaterEqual(state_before_undo["checkpoint"]["available_undos"], 1)

                    undo_res = await client.post("/api/undo")
                    self.assertEqual(undo_res.status_code, 200)
                    undo_body = undo_res.json()
                    self.assertTrue(undo_body["ok"])
                    self.assertEqual(tracked.read_text(encoding="utf-8"), "versao-original\n")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
