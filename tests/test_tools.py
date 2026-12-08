from __future__ import annotations

import asyncio
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from agent import Agent, ApprovalAction, ApprovalDecision, discover_context
from guardrails import GuardrailsConfig, build_guardrails
from providers.base import ModelResponse, ToolCall
from tools import (
    APPROVAL_REQUIRED_TOOLS,
    TOOLS,
    TOOL_SCHEMAS,
    _truncate,
    build_tools,
    tool_apply_patch,
    tool_bash,
    tool_bash_async,
    tool_find_files,
    tool_grep,
    tool_list_dir,
    tool_read_file,
    tool_search_replace,
    tool_write_file,
)


def _create_escaping_link(
    root: pathlib.Path,
    outside: pathlib.Path,
    outside_file: pathlib.Path,
    link_name: str,
    dir_name: str,
) -> str | None:
    link_path = root / link_name
    try:
        os.symlink(outside_file, link_path)
        return link_name
    except OSError:
        if os.name == "nt":
            junction = root / dir_name
            proc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                return dir_name
        return None


class TestTruncate(unittest.TestCase):
    def test_returns_text_unchanged_below_and_at_limit(self) -> None:
        self.assertEqual(_truncate("short", 10), "short")
        self.assertEqual(_truncate("0123456789", 10), "0123456789")

    def test_truncates_and_appends_marker_above_limit(self) -> None:
        self.assertEqual(_truncate("0123456789abcdef", 10), "0123456789\n[truncado]")


class TestFileTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_write_file_creates_parents_writes_utf8_and_overwrites(self) -> None:
        target = self.root / "nested" / "deep" / "notes.txt"
        first_content = "olá mundo — ação"

        res1 = tool_write_file(str(target), first_content)
        self.assertEqual(res1, f"escreveu {len(first_content)} bytes")
        self.assertEqual(target.read_text(encoding="utf-8"), first_content)

        second_content = "updated"
        res2 = tool_write_file(str(target), second_content)
        self.assertEqual(res2, f"escreveu {len(second_content)} bytes")
        self.assertEqual(target.read_text(encoding="utf-8"), second_content)

    def test_read_file_line_numbering_and_pagination(self) -> None:
        target = self.root / "lines.txt"
        target.write_text("alpha\nbeta\ngamma\ndelta\nepsilon\n", encoding="utf-8")

        full = tool_read_file(str(target))
        self.assertEqual(
            full,
            "   1: alpha\n   2: beta\n   3: gamma\n   4: delta\n   5: epsilon",
        )

        page = tool_read_file(str(target), offset=1, limit=2)
        self.assertEqual(page, "   1: beta\n   2: gamma")

    def test_read_file_replaces_invalid_utf8_bytes(self) -> None:
        target = self.root / "binary.txt"
        target.write_bytes(b"ok\xff\xfebad")

        out = tool_read_file(str(target))
        self.assertIn("ok", out)
        self.assertIn("bad", out)
        self.assertIn("\ufffd", out)

    def test_read_file_truncates_large_output(self) -> None:
        target = self.root / "large.txt"
        target.write_text(("x" * 200 + "\n") * 200, encoding="utf-8")

        out = tool_read_file(str(target))
        self.assertTrue(out.endswith("\n[truncado]"))
        self.assertEqual(len(out), 25_000 + len("\n[truncado]"))

    def test_read_file_missing_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            tool_read_file(str(self.root / "does_not_exist.txt"))

    def test_search_replace_unique_match_succeeds(self) -> None:
        target = self.root / "code.py"
        target.write_text("x = 1\ny = 2\n", encoding="utf-8")

        res = tool_search_replace(str(target), "x = 1", "x = 42")
        self.assertEqual(res, "OK")
        self.assertEqual(target.read_text(encoding="utf-8"), "x = 42\ny = 2\n")

    def test_search_replace_zero_matches_leaves_file_unchanged(self) -> None:
        target = self.root / "code.py"
        original = "x = 1\ny = 2\n"
        target.write_text(original, encoding="utf-8")

        res = tool_search_replace(str(target), "z = 3", "z = 9")
        self.assertTrue(res.startswith("ERRO:"))
        self.assertIn("0x", res)
        self.assertEqual(target.read_text(encoding="utf-8"), original)

    def test_search_replace_multiple_matches_leaves_file_unchanged(self) -> None:
        target = self.root / "dup.txt"
        original = "token\nother\ntoken\n"
        target.write_text(original, encoding="utf-8")

        res = tool_search_replace(str(target), "token", "replaced")
        self.assertTrue(res.startswith("ERRO:"))
        self.assertIn("2x", res)
        self.assertEqual(target.read_text(encoding="utf-8"), original)


class TestToolGrep(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_literal_search_across_nested_files_and_single_file(self) -> None:
        (self.root / "alpha.py").write_text("first\nhello world [literal]\nlast\n", encoding="utf-8")
        nested = self.root / "pkg" / "beta.txt"
        nested.parent.mkdir(parents=True)
        nested.write_text("hello world [literal] again\nother\n", encoding="utf-8")
        (self.root / "unused.txt").write_text("nothing here\n", encoding="utf-8")

        dir_out = tool_grep("hello world [literal]", path=str(self.root))
        self.assertEqual(
            dir_out.splitlines(),
            [
                "alpha.py:2: hello world [literal]",
                "pkg/beta.txt:1: hello world [literal] again",
            ],
        )

        file_out = tool_grep("hello world [literal]", path=str(nested))
        self.assertEqual(file_out, f"{nested.as_posix()}:1: hello world [literal] again")

    def test_regex_search_and_invalid_regex_error(self) -> None:
        target = self.root / "funcs.py"
        target.write_text("def calc_1():\n    pass\ndef other():\ndef calc_42():\n", encoding="utf-8")

        out = tool_grep(r"def\s+calc_\d+", path=str(self.root), regex=True)
        self.assertEqual(
            out.splitlines(),
            [
                "funcs.py:1: def calc_1():",
                "funcs.py:4: def calc_42():",
            ],
        )

        err = tool_grep("[unclosed", path=str(self.root), regex=True)
        self.assertTrue(err.startswith("ERRO: expressão regular inválida:"))

    def test_file_pattern_filters_directory_walk(self) -> None:
        (self.root / "app.py").write_text("TARGET_TOKEN = 1\n", encoding="utf-8")
        (self.root / "notes.md").write_text("TARGET_TOKEN in docs\n", encoding="utf-8")
        sub = self.root / "sub"
        sub.mkdir()
        (sub / "helper.py").write_text("return TARGET_TOKEN\n", encoding="utf-8")

        out = tool_grep("TARGET_TOKEN", path=str(self.root), file_pattern="*.py")
        self.assertEqual(
            out.splitlines(),
            [
                "app.py:1: TARGET_TOKEN = 1",
                "sub/helper.py:1: return TARGET_TOKEN",
            ],
        )

    def test_ignores_excluded_dirs_sensitive_files_and_binary_files(self) -> None:
        ignored_files = [
            ".git/config",
            "__pycache__/mod.py",
            ".venv/lib.py",
            "node_modules/pkg/index.js",
            ".env",
            ".env.local",
            "certs/private.key",
        ]
        for rel in ignored_files:
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("NEEDLE_SECRET\n", encoding="utf-8")

        (self.root / "binary.dat").write_bytes(b"NEEDLE_SECRET\x00binary_payload")
        (self.root / "visible.txt").write_text("NEEDLE_SECRET visible\n", encoding="utf-8")

        out = tool_grep("NEEDLE_SECRET", path=str(self.root))
        self.assertEqual(out, "visible.txt:1: NEEDLE_SECRET visible")

    def test_max_results_cap_and_zero_matches(self) -> None:
        target = self.root / "many.txt"
        target.write_text("\n".join(f"match line {i}" for i in range(1, 11)) + "\n", encoding="utf-8")

        capped = tool_grep("match line", path=str(self.root), max_results=3)
        self.assertEqual(
            capped.splitlines(),
            [
                "many.txt:1: match line 1",
                "many.txt:2: match line 2",
                "many.txt:3: match line 3",
                "[limite de 3 resultados atingido]",
            ],
        )

        exact = tool_grep("match line", path=str(self.root), max_results=10)
        self.assertEqual(len(exact.splitlines()), 10)
        self.assertNotIn("[limite de", exact)

        none_out = tool_grep("DOES_NOT_EXIST_XYZ", path=str(self.root))
        self.assertEqual(none_out, "Nenhuma ocorrência encontrada.")

    def test_error_handling_for_empty_pattern_invalid_limit_and_missing_path(self) -> None:
        self.assertEqual(
            tool_grep("", path=str(self.root)),
            "ERRO: padrão de busca não pode ser vazio",
        )
        self.assertEqual(
            tool_grep("abc", path=str(self.root), max_results=0),
            "ERRO: max_results deve ser maior que zero",
        )
        self.assertEqual(
            tool_grep("abc", path=str(self.root), max_results=-1),
            "ERRO: max_results deve ser maior que zero",
        )
        missing = self.root / "no_such_dir"
        err = tool_grep("abc", path=str(missing))
        self.assertTrue(err.startswith("ERRO: caminho não encontrado:"))

    def test_performance_200_files_under_500ms(self) -> None:
        for d in range(10):
            subdir = self.root / f"dir_{d:02d}"
            subdir.mkdir()
            for f in range(20):
                content = f"line 1\nline 2\nfile {d}_{f}\n"
                if d == 9 and f == 19:
                    content += "NEEDLE_PERF_TARGET\n"
                (subdir / f"file_{f:02d}.py").write_text(content, encoding="utf-8")

        tool_grep("__WARMUP_ABSENT_TOKEN__", path=str(self.root))

        start = time.perf_counter()
        out = tool_grep("NEEDLE_PERF_TARGET", path=str(self.root))
        elapsed = time.perf_counter() - start

        self.assertEqual(out, "dir_09/file_19.py:4: NEEDLE_PERF_TARGET")
        self.assertLess(elapsed, 0.5, f"grep over 200 files took {elapsed:.3f}s (>= 0.5s)")


class TestToolListDir(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = pathlib.Path(self._tmp.name).resolve()
        self.root = base / "workspace"
        self.outside = base / "outside"
        self.root.mkdir()
        self.outside.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_depth_1_vs_depth_2_and_3_with_trailing_slash_on_dirs(self) -> None:
        (self.root / "alpha.py").write_text("a = 1\n", encoding="utf-8")
        (self.root / "z.txt").write_text("z\n", encoding="utf-8")
        deep = self.root / "pkg" / "sub"
        deep.mkdir(parents=True)
        (self.root / "pkg" / "beta.py").write_text("b = 2\n", encoding="utf-8")
        (deep / "gamma.py").write_text("c = 3\n", encoding="utf-8")

        depth1 = tool_list_dir(path=str(self.root), max_depth=1)
        self.assertEqual(depth1.splitlines(), ["alpha.py", "pkg/", "z.txt"])

        depth2 = tool_list_dir(path=str(self.root), max_depth=2)
        self.assertEqual(
            depth2.splitlines(),
            ["alpha.py", "pkg/", "  beta.py", "  sub/", "z.txt"],
        )

        depth3 = tool_list_dir(path=str(self.root), max_depth=3)
        self.assertEqual(
            depth3.splitlines(),
            ["alpha.py", "pkg/", "  beta.py", "  sub/", "    gamma.py", "z.txt"],
        )

    def test_skips_ignored_dirs_sensitive_files_and_escaping_links(self) -> None:
        for rel in (
            ".git/config",
            "__pycache__/mod.pyc",
            ".venv/lib.py",
            "node_modules/pkg/index.js",
            ".env",
            ".env.local",
            "certs/private.key",
        ):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("secret\n", encoding="utf-8")

        (self.root / "visible.py").write_text("ok = True\n", encoding="utf-8")
        outside_file = self.outside / "leaked.txt"
        outside_file.write_text("outside\n", encoding="utf-8")
        link_created = _create_escaping_link(
            self.root, self.outside, outside_file, "escape_link.txt", "escape_dir"
        )

        out = tool_list_dir(path=str(self.root), max_depth=3)
        self.assertEqual(out.splitlines(), ["certs/", "visible.py"])
        self.assertNotIn(".env", out)
        self.assertNotIn(".git", out)
        self.assertNotIn("__pycache__", out)
        self.assertNotIn("node_modules", out)
        self.assertNotIn("private.key", out)
        if link_created is not None:
            self.assertNotIn(link_created, out)
            self.assertNotIn("leaked.txt", out)

    def test_empty_directory_and_only_hidden_ignored_entries(self) -> None:
        empty_dir = self.root / "empty"
        empty_dir.mkdir()
        self.assertEqual(tool_list_dir(path=str(empty_dir)), "Diretório vazio.")

        (empty_dir / ".env").write_text("KEY=1\n", encoding="utf-8")
        (empty_dir / "__pycache__").mkdir()
        self.assertEqual(tool_list_dir(path=str(empty_dir)), "Diretório vazio.")

    def test_error_handling_for_invalid_depth_missing_path_and_file_path(self) -> None:
        self.assertEqual(
            tool_list_dir(path=str(self.root), max_depth=0),
            "ERRO: max_depth deve ser maior que zero",
        )
        self.assertEqual(
            tool_list_dir(path=str(self.root), max_depth=-2),
            "ERRO: max_depth deve ser maior que zero",
        )

        missing = self.root / "does_not_exist"
        self.assertEqual(
            tool_list_dir(path=str(missing)),
            f"ERRO: caminho não encontrado: {missing}",
        )

        file_path = self.root / "single.txt"
        file_path.write_text("hi\n", encoding="utf-8")
        self.assertEqual(
            tool_list_dir(path=str(file_path)),
            f"ERRO: o caminho não é um diretório: {file_path}",
        )


class TestToolFindFiles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = pathlib.Path(self._tmp.name).resolve()
        self.root = base / "workspace"
        self.outside = base / "outside"
        self.root.mkdir()
        self.outside.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_filename_and_relative_path_glob_patterns(self) -> None:
        for rel in (
            "app.py",
            "docker-compose.yml",
            "deploy/docker-compose.prod.yml",
            "pkg/mod.py",
            "pkg/sub/helper.py",
            "pkg/readme.md",
            "other/script.py",
        ):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x\n", encoding="utf-8")

        py_files = tool_find_files(pattern="*.py", path=str(self.root))
        self.assertEqual(
            py_files.splitlines(),
            ["app.py", "other/script.py", "pkg/mod.py", "pkg/sub/helper.py"],
        )

        compose_files = tool_find_files(pattern="docker-compose*.yml", path=str(self.root))
        self.assertEqual(
            compose_files.splitlines(),
            ["deploy/docker-compose.prod.yml", "docker-compose.yml"],
        )

        pkg_py = tool_find_files(pattern="pkg/*.py", path=str(self.root))
        self.assertEqual(pkg_py.splitlines(), ["pkg/mod.py", "pkg/sub/helper.py"])

        pkg_py_win = tool_find_files(pattern=r"pkg\*.py", path=str(self.root))
        self.assertEqual(pkg_py_win.splitlines(), ["pkg/mod.py", "pkg/sub/helper.py"])

    def test_skips_ignored_dirs_sensitive_files_and_escaping_links(self) -> None:
        for rel in (
            ".git/config",
            "__pycache__/mod.py",
            ".venv/lib.py",
            "node_modules/pkg/index.js",
            ".env",
            ".env.local",
            "certs/private.key",
            "src/app.py",
        ):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("content\n", encoding="utf-8")

        outside_file = self.outside / "leaked.py"
        outside_file.write_text("outside\n", encoding="utf-8")
        link_created = _create_escaping_link(
            self.root, self.outside, outside_file, "escape_link.py", "escape_dir"
        )

        out = tool_find_files(pattern="*", path=str(self.root))
        self.assertEqual(out, "src/app.py")
        if link_created is not None:
            self.assertNotIn("leaked.py", out)
            self.assertNotIn(link_created, out)

    def test_zero_matches_and_error_handling(self) -> None:
        (self.root / "notes.txt").write_text("hello\n", encoding="utf-8")

        self.assertEqual(
            tool_find_files(pattern="*.rs", path=str(self.root)),
            "Nenhum arquivo encontrado.",
        )
        self.assertEqual(
            tool_find_files(pattern="", path=str(self.root)),
            "ERRO: padrão de busca não pode ser vazio",
        )
        self.assertEqual(
            tool_find_files(pattern="   ", path=str(self.root)),
            "ERRO: padrão de busca não pode ser vazio",
        )

        missing = self.root / "missing_dir"
        self.assertEqual(
            tool_find_files(pattern="*", path=str(missing)),
            f"ERRO: caminho não encontrado: {missing}",
        )

        file_path = self.root / "notes.txt"
        self.assertEqual(
            tool_find_files(pattern="*", path=str(file_path)),
            f"ERRO: o caminho não é um diretório: {file_path}",
        )

    def test_performance_500_files_under_300ms(self) -> None:
        for d in range(25):
            subdir = self.root / f"dir_{d:02d}"
            subdir.mkdir()
            for f in range(20):
                ext = ".py" if f == 19 else ".txt"
                (subdir / f"file_{f:02d}{ext}").write_text("x\n", encoding="utf-8")

        tool_find_files(pattern="*.__warmup__", path=str(self.root))

        start = time.perf_counter()
        out = tool_find_files(pattern="*.py", path=str(self.root))
        elapsed = time.perf_counter() - start

        lines = out.splitlines()
        self.assertEqual(len(lines), 25)
        self.assertEqual(lines[0], "dir_00/file_19.py")
        self.assertEqual(lines[-1], "dir_24/file_19.py")
        self.assertLess(elapsed, 0.3, f"find_files over 500 files took {elapsed:.3f}s (>= 0.3s)")


class TestToolBash(unittest.TestCase):
    def test_captures_exit_zero_stdout_and_stderr(self) -> None:
        cmd = f'"{sys.executable}" -c "import sys; print(\'out_msg\'); print(\'err_msg\', file=sys.stderr)"'
        out = tool_bash(cmd)
        self.assertTrue(out.startswith("exit=0\n"))
        self.assertIn("stdout:\nout_msg", out)
        self.assertIn("stderr:\nerr_msg", out)

    def test_captures_nonzero_exit_code(self) -> None:
        cmd = f'"{sys.executable}" -c "import sys; sys.exit(7)"'
        out = tool_bash(cmd)
        self.assertTrue(out.startswith("exit=7\n"))

    def test_tool_bash_async_does_not_block_concurrent_event_loop_tasks(self) -> None:
        self.assertIs(TOOLS["bash"], tool_bash_async)
        cmd = f'"{sys.executable}" -c "import time; time.sleep(0.25); print(\'async_done\')"'

        async def run_concurrently() -> tuple[str, int]:
            done = asyncio.Event()
            ticks = 0

            async def ticker() -> None:
                nonlocal ticks
                while not done.is_set():
                    ticks += 1
                    await asyncio.sleep(0.02)

            async def run_shell() -> str:
                try:
                    return await tool_bash_async(cmd)
                finally:
                    done.set()

            out, _ = await asyncio.gather(run_shell(), ticker())
            return out, ticks

        out, ticks = asyncio.run(run_concurrently())
        self.assertTrue(out.startswith("exit=0\n"))
        self.assertIn("async_done", out)
        self.assertGreaterEqual(ticks, 3)


class TestDiscoverContext(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_collects_agents_md_from_parent_to_child_in_order(self) -> None:
        parent_dir = self.root / "workspace"
        mid_dir = parent_dir / "pkg"
        leaf_dir = mid_dir / "sub"
        leaf_dir.mkdir(parents=True)

        parent_md = parent_dir / "AGENTS.md"
        leaf_md = leaf_dir / "AGENTS.md"
        parent_md.write_text("ROOT_RULES", encoding="utf-8")
        leaf_md.write_text("LEAF_RULES", encoding="utf-8")

        ctx = discover_context(leaf_dir)

        parent_tag = f"<ctx path='{parent_md}'>\nROOT_RULES\n</ctx>"
        leaf_tag = f"<ctx path='{leaf_md}'>\nLEAF_RULES\n</ctx>"
        self.assertIn(parent_tag, ctx)
        self.assertIn(leaf_tag, ctx)
        self.assertLess(ctx.index(parent_tag), ctx.index(leaf_tag))
        self.assertNotIn(str(mid_dir / "AGENTS.md"), ctx)


class TestToolSpecsApprovalMetadata(unittest.TestCase):
    def test_approval_required_tools_and_clean_schemas(self) -> None:
        self.assertEqual(
            APPROVAL_REQUIRED_TOOLS,
            frozenset({"bash", "write_file", "search_replace", "apply_patch"}),
        )
        for schema in TOOL_SCHEMAS:
            self.assertEqual(set(schema.keys()), {"name", "description", "parameters"})


class TestWorkspaceBoundTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = pathlib.Path(self._tmp.name).resolve()
        self.root_a = base / "ws_a"
        self.root_b = base / "ws_b"
        self.root_a.mkdir()
        self.root_b.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _extract_bash_stdout(output: str) -> str:
        after_stdout = output.split("stdout:\n", 1)[1]
        return after_stdout.split("\nstderr:\n", 1)[0].strip()

    def test_file_and_search_tools_resolve_relative_paths_against_root_dir_without_chdir(self) -> None:
        cwd_before = pathlib.Path.cwd()

        tool_write_file("sub/item.txt", "alpha_1\nalpha_2\n", root_dir=self.root_a)
        tool_write_file("sub/item.txt", "beta_1\n", root_dir=self.root_b)
        tool_write_file("only_a.txt", "a\n", root_dir=self.root_a)
        tool_write_file("only_b.txt", "b\n", root_dir=self.root_b)

        self.assertEqual(
            (self.root_a / "sub" / "item.txt").read_text(encoding="utf-8"),
            "alpha_1\nalpha_2\n",
        )
        self.assertEqual(
            (self.root_b / "sub" / "item.txt").read_text(encoding="utf-8"),
            "beta_1\n",
        )

        read_a = tool_read_file("sub/item.txt", root_dir=self.root_a)
        read_b = tool_read_file("sub/item.txt", root_dir=self.root_b)
        self.assertIn("alpha_1", read_a)
        self.assertNotIn("beta_1", read_a)
        self.assertIn("beta_1", read_b)
        self.assertNotIn("alpha_1", read_b)

        self.assertEqual(
            tool_search_replace("sub/item.txt", "alpha_2", "alpha_updated", root_dir=self.root_a),
            "OK",
        )
        self.assertEqual(
            (self.root_b / "sub" / "item.txt").read_text(encoding="utf-8"),
            "beta_1\n",
        )

        self.assertEqual(
            tool_grep("alpha_updated", path=".", root_dir=self.root_a),
            "sub/item.txt:2: alpha_updated",
        )
        self.assertEqual(
            tool_grep("alpha_updated", path=".", root_dir=self.root_b),
            "Nenhuma ocorrência encontrada.",
        )
        self.assertEqual(
            tool_grep("beta_1", path="sub/item.txt", root_dir=self.root_b),
            "sub/item.txt:1: beta_1",
        )

        list_a = tool_list_dir(".", max_depth=2, root_dir=self.root_a)
        list_b = tool_list_dir(".", max_depth=2, root_dir=self.root_b)
        self.assertIn("only_a.txt", list_a)
        self.assertNotIn("only_b.txt", list_a)
        self.assertIn("only_b.txt", list_b)
        self.assertNotIn("only_a.txt", list_b)

        self.assertEqual(
            tool_find_files("*.txt", path=".", root_dir=self.root_a).splitlines(),
            ["only_a.txt", "sub/item.txt"],
        )
        self.assertEqual(
            tool_find_files("*.txt", path=".", root_dir=self.root_b).splitlines(),
            ["only_b.txt", "sub/item.txt"],
        )
        self.assertEqual(pathlib.Path.cwd(), cwd_before)

    def test_bash_and_bash_async_respect_explicit_cwd_without_chdir(self) -> None:
        cwd_before = pathlib.Path.cwd()
        cmd = f'"{sys.executable}" -c "import os; print(os.getcwd())"'

        sync_out = tool_bash(cmd, cwd=self.root_a)
        async_out = asyncio.run(tool_bash_async(cmd, cwd=self.root_b))

        self.assertTrue(sync_out.startswith("exit=0\n"))
        self.assertTrue(async_out.startswith("exit=0\n"))
        self.assertEqual(
            pathlib.Path(self._extract_bash_stdout(sync_out)).resolve(),
            self.root_a,
        )
        self.assertEqual(
            pathlib.Path(self._extract_bash_stdout(async_out)).resolve(),
            self.root_b,
        )
        self.assertEqual(pathlib.Path.cwd(), cwd_before)

    def test_build_tools_binds_all_native_tools_and_blocks_kwarg_injection(self) -> None:
        tools_a = build_tools(self.root_a)
        tools_b = build_tools(self.root_b)
        tools_default = build_tools(None)

        self.assertEqual(set(tools_a.keys()), set(TOOLS.keys()))
        self.assertEqual(set(tools_b.keys()), set(TOOLS.keys()))
        self.assertEqual(set(tools_default.keys()), set(TOOLS.keys()))
        for schema in TOOL_SCHEMAS:
            props = schema["parameters"]["properties"]
            self.assertNotIn("root_dir", props)
            self.assertNotIn("cwd", props)

        tools_a["write_file"](path="note.txt", content="from_a_v1\n")
        tools_b["write_file"](path="note.txt", content="from_b_v1\n")
        self.assertIn("from_a_v1", tools_a["read_file"](path="note.txt"))
        self.assertIn("from_b_v1", tools_b["read_file"](path="note.txt"))

        self.assertEqual(
            tools_a["search_replace"](path="note.txt", search="from_a_v1", replace="from_a_v2"),
            "OK",
        )
        self.assertEqual(tools_a["grep"](pattern="from_a_v2", path="."), "note.txt:1: from_a_v2")
        self.assertEqual(tools_a["list_dir"](path="."), "note.txt")
        self.assertEqual(tools_a["find_files"](pattern="*.txt", path="."), "note.txt")

        cmd = f'"{sys.executable}" -c "import os; print(os.getcwd())"'

        async def run_bash_pair() -> tuple[str, str]:
            return await asyncio.gather(tools_a["bash"](cmd), tools_b["bash"](cmd))

        bash_a, bash_b = asyncio.run(run_bash_pair())
        self.assertEqual(pathlib.Path(self._extract_bash_stdout(bash_a)).resolve(), self.root_a)
        self.assertEqual(pathlib.Path(self._extract_bash_stdout(bash_b)).resolve(), self.root_b)

        with self.assertRaises(TypeError):
            tools_a["read_file"](path="note.txt", root_dir=str(self.root_b))
        with self.assertRaises(TypeError):
            tools_default["read_file"](path="note.txt", root_dir=str(self.root_b))
        with self.assertRaises(TypeError):
            asyncio.run(tools_a["bash"](cmd="echo ok", cwd=str(self.root_b)))
        with self.assertRaises(TypeError):
            asyncio.run(tools_default["bash"](cmd="echo ok", cwd=str(self.root_b)))


class _SequenceProvider:
    model = "fake-patch-model"

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)

    async def complete(self, messages, tools) -> ModelResponse:
        del messages, tools
        if self._responses:
            return self._responses.pop(0)
        return ModelResponse(content="ok", cost=0.0)


class TestApplyPatch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = pathlib.Path(self._tmp.name).resolve()
        self.root = base / "ws"
        self.outside = base / "outside"
        self.root.mkdir()
        self.outside.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_three_file_patch_create_edit_delete_and_prefix_variants(self) -> None:
        (self.root / "app.py").write_text("line1\nold_val\nline3\n", encoding="utf-8")
        (self.root / "obsolete.py").write_text("bye\n", encoding="utf-8")

        patch = (
            "diff --git a/sub/created.py b/sub/created.py\n"
            "new file mode 100644\n"
            "--- /dev/null\t2026-12-07 10:00:00\n"
            "+++ b/sub/created.py\t2026-12-07 10:00:01\n"
            "@@ -0,0 +1,2 @@\n"
            "+x = 1\n"
            "+y = 2\n"
            "--- app.py\t2026-12-07 10:00:00\n"
            "+++ app.py\t2026-12-07 10:00:01\n"
            "@@ -1,3 +1,3 @@\n"
            " line1\n"
            "-old_val\n"
            "+new_val\n"
            " line3\n"
            "--- a/obsolete.py\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            "-bye\n"
        )
        res = tool_apply_patch(patch, root_dir=self.root)
        self.assertIn("3 arquivos", res)
        self.assertEqual((self.root / "sub" / "created.py").read_text(encoding="utf-8"), "x = 1\ny = 2\n")
        self.assertEqual((self.root / "app.py").read_text(encoding="utf-8"), "line1\nnew_val\nline3\n")
        self.assertFalse((self.root / "obsolete.py").exists())

    def test_atomicity_on_hunk_mismatch_leaves_workspace_untouched(self) -> None:
        (self.root / "edit_ok.py").write_text("a\nb\nc\n", encoding="utf-8")
        (self.root / "bad_hunk.py").write_text("alpha\nbeta\n", encoding="utf-8")

        patch = (
            "--- /dev/null\n"
            "+++ b/new_never.py\n"
            "@@ -0,0 +1 @@\n"
            "+created\n"
            "--- a/edit_ok.py\n"
            "+++ b/edit_ok.py\n"
            "@@ -1,3 +1,3 @@\n"
            " a\n"
            "-b\n"
            "+B\n"
            " c\n"
            "--- a/bad_hunk.py\n"
            "+++ b/bad_hunk.py\n"
            "@@ -1,2 +1,2 @@\n"
            " alpha\n"
            "-MISSING_LINE\n"
            "+replaced\n"
        )
        res = tool_apply_patch(patch, root_dir=self.root)
        self.assertTrue(res.startswith("ERRO:"))
        self.assertIn("bad_hunk.py", res)
        self.assertIn("hunk #1", res)
        self.assertFalse((self.root / "new_never.py").exists())
        self.assertEqual((self.root / "edit_ok.py").read_text(encoding="utf-8"), "a\nb\nc\n")
        self.assertEqual((self.root / "bad_hunk.py").read_text(encoding="utf-8"), "alpha\nbeta\n")

    def test_atomicity_on_os_replace_failure_rolls_back_prior_files(self) -> None:
        (self.root / "first.txt").write_text("before\n", encoding="utf-8")
        (self.root / "second.txt").write_text("two\n", encoding="utf-8")
        patch = (
            "--- /dev/null\n"
            "+++ b/nested/brand_new.txt\n"
            "@@ -0,0 +1 @@\n"
            "+fresh\n"
            "--- a/first.txt\n"
            "+++ b/first.txt\n"
            "@@ -1 +1 @@\n"
            "-before\n"
            "+after\n"
            "--- a/second.txt\n"
            "+++ b/second.txt\n"
            "@@ -1 +1 @@\n"
            "-two\n"
            "+TWO\n"
        )
        real_replace = os.replace
        calls = 0

        def flaky_replace(src, dst):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError("simulated disk failure")
            return real_replace(src, dst)

        with mock.patch("tools.patch.os.replace", side_effect=flaky_replace):
            res = tool_apply_patch(patch, root_dir=self.root)

        self.assertTrue(res.startswith("ERRO:"))
        self.assertIn("alterações revertidas", res)
        self.assertFalse((self.root / "nested" / "brand_new.txt").exists())
        self.assertFalse((self.root / "nested").exists())
        self.assertEqual((self.root / "first.txt").read_text(encoding="utf-8"), "before\n")
        self.assertEqual((self.root / "second.txt").read_text(encoding="utf-8"), "two\n")

    def test_line_displacement_fuzz_and_rejection_rules(self) -> None:
        lines = [f"pad{i}" for i in range(10)] + ["STALE_OUTER", "ctx_inner", "target_old", "ctx2"]
        (self.root / "shifted.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        patch = (
            "--- a/shifted.txt\n"
            "+++ b/shifted.txt\n"
            "@@ -5,4 +5,4 @@\n"
            " expected_top\n"
            " ctx_inner\n"
            "-target_old\n"
            "+target_new\n"
            " ctx2\n"
        )
        res = tool_apply_patch(patch, root_dir=self.root)
        self.assertTrue(res.startswith("Patch aplicado"), res)
        updated = (self.root / "shifted.txt").read_text(encoding="utf-8").splitlines()
        self.assertIn("STALE_OUTER", updated)
        self.assertIn("target_new", updated)
        self.assertNotIn("target_old", updated)

        # Fuzz=2 trims up to 2 stale outer context lines on both ends
        (self.root / "fuzz2.txt").write_text(
            "hdr0\nstale_a\nstale_b\ntarget_line\nstale_c\nstale_d\n",
            encoding="utf-8",
        )
        fuzz2_patch = (
            "--- a/fuzz2.txt\n"
            "+++ b/fuzz2.txt\n"
            "@@ -2,5 +2,5 @@\n"
            " old_a\n"
            " old_b\n"
            "-target_line\n"
            "+TARGET_OK\n"
            " old_c\n"
            " old_d\n"
        )
        self.assertTrue(tool_apply_patch(fuzz2_patch, root_dir=self.root).startswith("Patch aplicado"))
        self.assertEqual(
            (self.root / "fuzz2.txt").read_text(encoding="utf-8"),
            "hdr0\nstale_a\nstale_b\nTARGET_OK\nstale_c\nstale_d\n",
        )

        # Ambiguous equidistant match must fail
        (self.root / "ambig.txt").write_text("dup\nx\ndup\n", encoding="utf-8")
        ambig_patch = (
            "--- a/ambig.txt\n"
            "+++ b/ambig.txt\n"
            "@@ -2,1 +2,1 @@\n"
            "-dup\n"
            "+ONE\n"
        )
        res_ambig = tool_apply_patch(ambig_patch, root_dir=self.root)
        self.assertIn("ambígua", res_ambig)
        self.assertEqual((self.root / "ambig.txt").read_text(encoding="utf-8"), "dup\nx\ndup\n")

        # Deletion line mismatch cannot be bypassed by fuzz
        (self.root / "strict.txt").write_text("top\nactual\nbot\n", encoding="utf-8")
        strict_patch = (
            "--- a/strict.txt\n"
            "+++ b/strict.txt\n"
            "@@ -1,3 +1,3 @@\n"
            " top\n"
            "-wrong_del\n"
            "+new_val\n"
            " bot\n"
        )
        res_strict = tool_apply_patch(strict_patch, root_dir=self.root)
        self.assertTrue(res_strict.startswith("ERRO:"))
        self.assertEqual((self.root / "strict.txt").read_text(encoding="utf-8"), "top\nactual\nbot\n")

    def test_zero_count_pure_insertions_start_mid_end(self) -> None:
        (self.root / "ins.txt").write_text("L1\nL2\nL3\n", encoding="utf-8")
        patch = (
            "--- a/ins.txt\n"
            "+++ b/ins.txt\n"
            "@@ -0,0 +1,1 @@\n"
            "+TOP\n"
            "@@ -2,0 +4,1 @@\n"
            "+MID\n"
            "@@ -3,0 +6,1 @@\n"
            "+BOT\n"
        )
        res = tool_apply_patch(patch, root_dir=self.root)
        self.assertTrue(res.startswith("Patch aplicado"), res)
        self.assertEqual((self.root / "ins.txt").read_text(encoding="utf-8"), "TOP\nL1\nL2\nMID\nL3\nBOT\n")

    def test_preserves_crlf_lf_and_no_newline_at_eof(self) -> None:
        (self.root / "crlf.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
        (self.root / "lf.txt").write_bytes(b"one\ntwo\nthree\n")
        (self.root / "noeol.txt").write_bytes(b"first\nlast")

        lf_patch = (
            "--- a/crlf.txt\n"
            "+++ b/crlf.txt\n"
            "@@ -1,3 +1,3 @@\n"
            " one\n"
            "-two\n"
            "+TWO\n"
            " three\n"
            "--- a/lf.txt\r\n"
            "+++ b/lf.txt\r\n"
            "@@ -1,3 +1,3 @@\r\n"
            " one\r\n"
            "-two\r\n"
            "+TWO\r\n"
            " three\r\n"
            "--- a/noeol.txt\n"
            "+++ b/noeol.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " first\n"
            "-last\n"
            "\\ No newline at end of file\n"
            "+LAST\n"
            "\\ No newline at end of file\n"
        )
        res = tool_apply_patch(lf_patch, root_dir=self.root)
        self.assertTrue(res.startswith("Patch aplicado"), res)
        self.assertEqual((self.root / "crlf.txt").read_bytes(), b"one\r\nTWO\r\nthree\r\n")
        self.assertEqual((self.root / "lf.txt").read_bytes(), b"one\nTWO\nthree\n")
        self.assertEqual((self.root / "noeol.txt").read_bytes(), b"first\nLAST")

    def test_empty_create_delete_and_rename(self) -> None:
        (self.root / "old_empty.txt").write_bytes(b"")
        (self.root / "src.txt").write_text("alpha\nbeta\n", encoding="utf-8")

        patch = (
            "diff --git a/new_empty.txt b/new_empty.txt\n"
            "new file mode 100644\n"
            "index 0000000..e69de29\n"
            "diff --git a/old_empty.txt b/old_empty.txt\n"
            "deleted file mode 100644\n"
            "--- a/old_empty.txt\n"
            "+++ /dev/null\n"
            "diff --git a/src.txt b/dst.txt\n"
            "similarity index 80%\n"
            "rename from src.txt\n"
            "rename to dst.txt\n"
            "--- a/src.txt\n"
            "+++ b/dst.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " alpha\n"
            "-beta\n"
            "+BETA\n"
        )
        res = tool_apply_patch(patch, root_dir=self.root)
        self.assertTrue(res.startswith("Patch aplicado"), res)
        self.assertEqual((self.root / "new_empty.txt").read_bytes(), b"")
        self.assertFalse((self.root / "old_empty.txt").exists())
        self.assertFalse((self.root / "src.txt").exists())
        self.assertEqual((self.root / "dst.txt").read_text(encoding="utf-8"), "alpha\nBETA\n")

    def test_blocks_outside_workspace_sensitive_files_and_symlinks(self) -> None:
        outside_file = self.outside / "secret.txt"
        outside_file.write_text("nope\n", encoding="utf-8")
        (self.root / ".env").write_text("API_KEY=123\n", encoding="utf-8")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("[core]\n", encoding="utf-8")

        sandbox = build_guardrails(GuardrailsConfig(root_dir=self.root))[0]

        cases = [
            f"--- /dev/null\n+++ {outside_file}\n@@ -0,0 +1 @@\n+x\n",
            "--- /dev/null\n+++ b/../outside/evil.txt\n@@ -0,0 +1 @@\n+x\n",
            "--- /dev/null\n+++ b/..\\outside\\evil.txt\n@@ -0,0 +1 @@\n+x\n",
            "--- a/.env\n+++ b/.env\n@@ -1 +1 @@\n-API_KEY=123\n+API_KEY=456\n",
            "--- a/.git/config\n+++ b/.git/config\n@@ -1 +1 @@\n-[core]\n+[evil]\n",
            "--- a/../../etc/passwd\n+++ b/../../etc/passwd\n@@ BROKEN @@\n",
        ]
        for patch in cases:
            self.assertFalse(sandbox.check_tool_call("apply_patch", {"patch": patch}).allowed)
            res = tool_apply_patch(patch, root_dir=self.root)
            self.assertTrue(res.startswith("ERRO:"), res)

        link_target = _create_escaping_link(
            self.root, self.outside, outside_file, "escape_file.txt", "escape_dir"
        )
        if link_target is not None:
            rel_path = f"{link_target}/pwn.txt" if link_target == "escape_dir" else link_target
            link_patch = f"--- /dev/null\n+++ b/{rel_path}\n@@ -0,0 +1 @@\n+x\n"
            self.assertFalse(sandbox.check_tool_call("apply_patch", {"patch": link_patch}).allowed)
            self.assertTrue(tool_apply_patch(link_patch, root_dir=self.root).startswith("ERRO:"))

    def test_rejects_duplicate_targets_binary_and_invalid_states(self) -> None:
        (self.root / "existing.txt").write_text("line1\nline2\n", encoding="utf-8")

        dup_patch = (
            "--- a/existing.txt\n+++ b/existing.txt\n@@ -1 +1 @@\n-line1\n+L1\n"
            "--- a/existing.txt\n+++ b/existing.txt\n@@ -2 +2 @@\n-line2\n+L2\n"
        )
        self.assertTrue(tool_apply_patch(dup_patch, root_dir=self.root).startswith("ERRO:"))
        self.assertEqual((self.root / "existing.txt").read_text(encoding="utf-8"), "line1\nline2\n")

        bin_patch = "diff --git a/a.bin b/a.bin\nBinary files a/a.bin and b/a.bin differ\n"
        self.assertIn("binário", tool_apply_patch(bin_patch, root_dir=self.root))

        create_exists = "--- /dev/null\n+++ b/existing.txt\n@@ -0,0 +1 @@\n+x\n"
        self.assertIn("já existe", tool_apply_patch(create_exists, root_dir=self.root))

        delete_partial = "--- a/existing.txt\n+++ /dev/null\n@@ -1,2 +1,1 @@\n line1\n-line2\n"
        self.assertTrue(tool_apply_patch(delete_partial, root_dir=self.root).startswith("ERRO:"))
        self.assertTrue((self.root / "existing.txt").exists())

    def test_agent_integration_sandbox_redaction_and_undo_last_turn(self) -> None:
        repo = self.root / "git_ws"
        repo.mkdir()
        subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True, capture_output=True)

        (repo / "mod.py").write_text("v = 1\n", encoding="utf-8")
        (repo / "gone.py").write_text("remove_me\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

        good_patch = (
            "--- /dev/null\n"
            "+++ b/added.py\n"
            "@@ -0,0 +1 @@\n"
            "+created = True\n"
            "--- a/mod.py\n"
            "+++ b/mod.py\n"
            "@@ -1 +1 @@\n"
            "-v = 1\n"
            "+v = 2\n"
            "--- a/gone.py\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            "-remove_me\n"
        )
        bad_patch = "--- /dev/null\n+++ b/../escaped_secret_AKIAIOSFODNN7EXAMPLE.txt\n@@ -0,0 +1 @@\n+bad\n"

        provider = _SequenceProvider(
            [
                ModelResponse(
                    content="",
                    tool_calls=[
                        ToolCall(id="c_bad", name="apply_patch", args={"patch": bad_patch}),
                        ToolCall(id="c_good", name="apply_patch", args={"patch": good_patch}),
                    ],
                ),
                ModelResponse(content="Patched!", cost=0.01),
            ]
        )

        approval_calls: list[str] = []

        def approve_cb(name: str, args: dict) -> ApprovalDecision:
            del args
            approval_calls.append(name)
            return ApprovalDecision(ApprovalAction.APPROVE)

        agent = Agent(
            model=provider,
            guardrails=build_guardrails(GuardrailsConfig(root_dir=repo)),
            tools=build_tools(repo),
            tool_schemas=list(TOOL_SCHEMAS),
            checkpointing=True,
            workspace_dir=repo,
            auto_approve=False,
            approval_callback=approve_cb,
        )

        out = asyncio.run(agent.run("apply both"))
        self.assertEqual(out, "Patched!")
        # Sandbox blocked bad_patch before approval callback; only good_patch asked approval.
        self.assertEqual(approval_calls, ["apply_patch"])
        self.assertTrue((repo / "added.py").exists())
        self.assertEqual((repo / "mod.py").read_text(encoding="utf-8"), "v = 2\n")
        self.assertFalse((repo / "gone.py").exists())

        # Secret token inside a failing apply_patch filename is redacted in tool output
        secret_err = asyncio.run(
            agent._execute_tool_call(
                "apply_patch",
                {
                    "patch": (
                        "--- a/missing_ghp_1234567890abcdefghij123456.txt\n"
                        "+++ b/missing_ghp_1234567890abcdefghij123456.txt\n"
                        "@@ -1 +1 @@\n-a\n+b\n"
                    )
                },
            )
        )
        self.assertIn("[REDACTED]", secret_err)
        self.assertNotIn("ghp_1234567890", secret_err)

        undo_res = agent.undo_last_turn()
        self.assertTrue(undo_res.ok, undo_res.message)
        self.assertFalse((repo / "added.py").exists())
        self.assertEqual((repo / "mod.py").read_text(encoding="utf-8"), "v = 1\n")
        self.assertEqual((repo / "gone.py").read_text(encoding="utf-8"), "remove_me\n")


if __name__ == "__main__":
    unittest.main()
