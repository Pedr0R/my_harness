from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock

import main
import ui
from agent import AgentEvent, EventType


class _TTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def _rich_ui(
    width: int = 80, level: str = ui.COLOR_NONE, unicode_ok: bool = True, theme: str = "dark"
) -> ui.TerminalUI:
    caps = ui.TerminalCapabilities(is_tty=True, color_level=level, unicode_supported=unicode_ok, width=width)
    return ui.TerminalUI(_TTY(), theme, caps)


_INFO = [
    ("Workspace", "~/projetos/my_harness"),
    ("Provedor", "Gemini (gemini-2.5-flash)"),
    ("Checkpoint", "● ativo"),
    ("Guardrails", "● 4 ativos · HitL manual"),
    ("Sessão", "session_20261205_010630"),
]


class TestCapabilities(unittest.TestCase):
    def test_non_tty_has_no_color_and_is_not_rich(self) -> None:
        caps = ui.TerminalCapabilities.detect(io.StringIO(), env={})
        self.assertFalse(caps.is_tty)
        self.assertEqual(caps.color_level, ui.COLOR_NONE)
        self.assertFalse(ui.TerminalUI(io.StringIO(), "dark", caps).rich)

    def test_no_color_term_dumb_and_plain_disable_color(self) -> None:
        for env, plain in (({"NO_COLOR": "1"}, False), ({"TERM": "dumb"}, False), ({}, True)):
            caps = ui.TerminalCapabilities.detect(_TTY(), env=env, plain=plain)
            self.assertEqual(caps.color_level, ui.COLOR_NONE, (env, plain))

    def test_color_levels_from_environment(self) -> None:
        tc = ui.TerminalCapabilities.detect(_TTY(), env={"COLORTERM": "truecolor"})
        self.assertEqual(tc.color_level, ui.COLOR_TRUECOLOR)
        c256 = ui.TerminalCapabilities.detect(_TTY(), env={"TERM": "xterm-256color"})
        self.assertEqual(c256.color_level, ui.COLOR_ANSI256)
        forced = ui.TerminalCapabilities.detect(io.StringIO(), env={"FORCE_COLOR": "1"})
        self.assertNotEqual(forced.color_level, ui.COLOR_NONE)

    def test_unicode_detection_follows_stream_encoding(self) -> None:
        class _Latin(_TTY):
            encoding = "cp1252"

        self.assertTrue(ui.TerminalCapabilities.detect(_TTY(), env={}).unicode_supported)
        self.assertFalse(ui.TerminalCapabilities.detect(_Latin(), env={}).unicode_supported)


class TestBanner(unittest.TestCase):
    def _assert_aligned(self, text: str) -> None:
        widths = {ui.display_width(line) for line in text.splitlines()}
        self.assertEqual(len(widths), 1, widths)

    def test_two_column_banner_is_aligned_at_80_columns(self) -> None:
        text = _rich_ui(80).render_banner("0.1.0", _INFO, "/sessions · /theme · exit")
        self._assert_aligned(text)
        self.assertIn("◈ myhns", text)
        self.assertIn("┬", text)
        self.assertIn("▐█ ▀ ▀ █▌", text)

    def test_banner_stacks_on_narrow_terminals(self) -> None:
        text = _rich_ui(55).render_banner("0.1.0", _INFO, "/sessions · /load · /undo · /theme · memory · exit")
        self._assert_aligned(text)
        self.assertNotIn("┬", text)
        self.assertNotIn("▐█", text)
        self.assertLessEqual(max(ui.display_width(line) for line in text.splitlines()), 55)

    def test_banner_ascii_fallback_has_no_unicode(self) -> None:
        text = _rich_ui(80, unicode_ok=False).render_banner("0.1.0", _INFO, "exit")
        self._assert_aligned(text)
        self.assertNotIn("╭", text)
        self.assertNotIn("▐", text)
        self.assertIn("+", text.splitlines()[0])

    def test_long_values_are_truncated_without_breaking_borders(self) -> None:
        info = [("Workspace", "x" * 300)] + _INFO[1:]
        self._assert_aligned(_rich_ui(80).render_banner("0.1.0", info, "exit"))


class TestAnsiAndTheme(unittest.TestCase):
    def test_plain_theme_and_color_none_emit_no_escapes(self) -> None:
        for u in (_rich_ui(level=ui.COLOR_NONE), _rich_ui(level=ui.COLOR_TRUECOLOR, theme="plain")):
            out = u.render_banner("0.1.0", _INFO, "exit") + u.render_approval_card("bash", {"cmd": "ls"})
            self.assertNotIn("\x1b", out)

    def test_truecolor_uses_palette_and_strip_ansi_roundtrips(self) -> None:
        u = _rich_ui(level=ui.COLOR_TRUECOLOR)
        painted = u.paint("oi", "brand")
        self.assertIn("\x1b[38;2;196;181;253m", painted)
        self.assertEqual(ui.strip_ansi(painted), "oi")
        self.assertEqual(ui.display_width(painted), 2)

    def test_ansi256_and_ansi16_fallbacks(self) -> None:
        self.assertIn("\x1b[38;5;", _rich_ui(level=ui.COLOR_ANSI256).paint("x", "brand"))
        self.assertIn("\x1b[95m", _rich_ui(level=ui.COLOR_ANSI16).paint("x", "brand"))

    def test_banner_with_colors_is_still_aligned(self) -> None:
        text = _rich_ui(80, level=ui.COLOR_TRUECOLOR).render_banner("0.1.0", _INFO, "exit")
        self.assertEqual(len({ui.display_width(line) for line in text.splitlines()}), 1)

    def test_theme_selection_and_unknown_name(self) -> None:
        u = _rich_ui()
        self.assertEqual(u.set_theme("light"), "light")
        self.assertEqual(u.theme.name, "light")
        self.assertEqual(u.set_theme("nope"), ui.DEFAULT_THEME)


class TestApprovalCard(unittest.TestCase):
    def test_bash_write_file_and_search_replace_previews(self) -> None:
        u = _rich_ui()
        bash = u.render_approval_card("bash", {"cmd": "pytest -q"})
        self.assertIn("Aprovação necessária", bash)
        self.assertIn("pytest -q", bash)
        write = u.render_approval_card("write_file", {"path": "a.py", "content": "x" * 42})
        self.assertIn("a.py", write)
        self.assertIn("42 chars", write)
        sr = u.render_approval_card("search_replace", {"path": "m.py", "search": "old", "replace": "new"})
        self.assertIn("- old", sr)
        self.assertIn("+ new", sr)
        for card in (bash, write, sr):
            self.assertEqual(len({ui.display_width(line) for line in card.splitlines()}), 1)

    def test_apply_patch_approval_card_and_main_formatters(self) -> None:
        u = _rich_ui(level=ui.COLOR_TRUECOLOR)
        patch = (
            "--- /dev/null\n"
            "+++ b/new.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+token = 'ghp_1234567890abcdefghij123456'\n"
            "+ok = 1\n"
            "--- a/app.py\n"
            "+++ b/app.py\n"
            "@@ -1 +1 @@\n"
            "-old_val\n"
            "+new_val\n"
        )
        card = u.render_approval_card("apply_patch", {"patch": patch})
        plain = ui.strip_ansi(card)
        self.assertEqual(len({ui.display_width(line) for line in card.splitlines()}), 1)
        self.assertIn("2 arquivos (+3/-1)", plain)
        self.assertIn("new.py", plain)
        self.assertIn("app.py", plain)
        self.assertIn("[REDACTED]", plain)
        self.assertNotIn("ghp_1234567890", plain)

        bad_card = u.render_approval_card("apply_patch", {"patch": "not a diff"})
        self.assertIn("diff inválido", ui.strip_ansi(bad_card))
        self.assertEqual(len({ui.display_width(line) for line in bad_card.splitlines()}), 1)

        prompt = main.format_approval_prompt("apply_patch", {"patch": patch}, max_preview=120)
        self.assertIn("apply_patch:", prompt)
        self.assertIn("create new.py (+2/-0)", prompt)
        self.assertIn("edit app.py (+1/-1)", prompt)

        evt_args = main._format_tool_event_args("apply_patch", {"patch": patch}, max_preview=80)
        self.assertIn("2 arquivos: new.py, app.py", evt_args)


class TestThemePersistence(unittest.TestCase):
    def test_save_load_preserves_other_keys_and_tolerates_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = pathlib.Path(td) / ".myhns" / "config.json"
            self.assertIsNone(ui.load_theme_preference(cfg))
            self.assertTrue(ui.save_theme_preference("light", cfg))
            self.assertEqual(ui.load_theme_preference(cfg), "light")

            cfg.write_text(json.dumps({"theme": "light", "other": 1}), encoding="utf-8")
            self.assertTrue(ui.save_theme_preference("ansi", cfg))
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8")), {"theme": "ansi", "other": 1})

            cfg.write_text("{not json", encoding="utf-8")
            self.assertIsNone(ui.load_theme_preference(cfg))
            self.assertTrue(ui.save_theme_preference("dark", cfg))
            self.assertFalse(ui.save_theme_preference("invalid", cfg))

    def test_build_ui_precedence_plain_flag_theme_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = pathlib.Path(td) / "config.json"
            ui.save_theme_preference("light", cfg)
            env = {"COLORTERM": "truecolor"}
            self.assertEqual(ui.build_ui(_TTY(), config_path=cfg, env=env).theme.name, "light")
            self.assertEqual(ui.build_ui(_TTY(), theme="ansi", config_path=cfg, env=env).theme.name, "ansi")
            forced_plain = ui.build_ui(_TTY(), theme="ansi", plain=True, config_path=cfg, env=env)
            self.assertEqual(forced_plain.theme.name, "plain")
            self.assertEqual(ui.build_ui(_TTY(), config_path=cfg, env={"NO_COLOR": "1"}).theme.name, "plain")

    def test_theme_command_switches_and_persists(self) -> None:
        u = _rich_ui()
        with tempfile.TemporaryDirectory() as td:
            cfg = pathlib.Path(td) / "config.json"
            main._handle_theme_command("light", u, cfg)
            self.assertEqual(u.theme.name, "light")
            self.assertEqual(ui.load_theme_preference(cfg), "light")
            main._handle_theme_command("bogus", u, cfg)
            self.assertEqual(u.theme.name, "light")
            main._handle_theme_command("", u, cfg)
        output = u.stream.getvalue()
        self.assertIn("Tema alterado para light", output)
        self.assertIn("Tema inválido", output)
        self.assertIn("Temas", output)
        self.assertIn("- print('=' * 60)", output)
        self.assertIn("+ ui.render_banner(...)", output)


class TestRichRenderer(unittest.TestCase):
    def _events(self) -> list[AgentEvent]:
        return [
            AgentEvent(type=EventType.TOKEN, text="Vou ler.\nOk"),
            AgentEvent(type=EventType.TOOL_START, tool_name="read_file", tool_args={"path": "a.py"}, tool_call_id="c1"),
            AgentEvent(type=EventType.TOOL_END, tool_name="read_file", tool_output="   1: X = 1", tool_call_id="c1"),
            AgentEvent(type=EventType.TOKEN, text="Pronto."),
            AgentEvent(type=EventType.FINAL, text="Pronto."),
        ]

    def test_rich_renderer_uses_tool_rail_and_single_header(self) -> None:
        u = _rich_ui()
        buf = io.StringIO()
        renderer = main.TerminalStreamRenderer(stream=buf, ui=u)
        for event in self._events():
            renderer.handle(event)
        out = buf.getvalue()
        self.assertEqual(renderer.final_text, "Pronto.")
        self.assertEqual(out.count("◈ myhns"), 1)
        self.assertIn("├─ ▸ read_file", out)
        self.assertIn("├─ ✓ read_file", out)
        self.assertIn("Vou ler.\n  Ok", out)
        self.assertNotIn("[Executando ferramenta]", out)

    def test_rich_renderer_marks_failed_tool(self) -> None:
        u = _rich_ui()
        buf = io.StringIO()
        renderer = main.TerminalStreamRenderer(stream=buf, ui=u)
        renderer.handle(AgentEvent(type=EventType.TOOL_END, tool_name="bash", tool_output="Erro: falhou"))
        self.assertIn("✕ bash", buf.getvalue())

    def test_plain_ui_keeps_legacy_output_without_ansi(self) -> None:
        plain = ui.TerminalUI(io.StringIO(), "plain", ui.TerminalCapabilities())
        buf = io.StringIO()
        renderer = main.TerminalStreamRenderer(stream=buf, ui=plain)
        for event in self._events():
            renderer.handle(event)
        out = buf.getvalue()
        self.assertIn("\nAgente: ", out)
        self.assertIn("[Executando ferramenta]: read_file (a.py)\n", out)
        self.assertNotIn("\x1b", out)

    def test_spinner_is_noop_without_rich_ui(self) -> None:
        plain = ui.TerminalUI(io.StringIO(), "dark", ui.TerminalCapabilities())
        spinner = ui.Spinner(plain)
        spinner.start()
        spinner.stop()
        self.assertEqual(plain.stream.getvalue(), "")

    def test_spinner_clears_line_on_stop(self) -> None:
        u = _rich_ui()
        spinner = ui.Spinner(u)
        with mock.patch("ui.time.sleep", lambda _s: None):
            spinner.start()
            spinner.stop()
        self.assertIn("\x1b[2K", u.stream.getvalue())

    def test_spinner_restarts_across_multiple_turns(self) -> None:
        u = _rich_ui()
        spinner = ui.Spinner(u)

        real_sleep = time.sleep

        def wait_for_growth(previous_len: int) -> None:
            deadline = time.monotonic() + 1.0
            while len(u.stream.getvalue()) <= previous_len and time.monotonic() < deadline:
                real_sleep(0.002)
            self.assertGreater(len(u.stream.getvalue()), previous_len)

        with mock.patch("ui.time.sleep", lambda _s: real_sleep(0.001)):
            spinner.start()
            wait_for_growth(0)
            spinner.stop()
            self.assertIsNone(spinner._thread)
            after_turn1 = u.stream.getvalue()
            self.assertIn("\x1b[2K", after_turn1)

            turn1_len = len(after_turn1)
            spinner.start()
            wait_for_growth(turn1_len)
            spinner.stop()
            self.assertIsNone(spinner._thread)
            turn2_output = u.stream.getvalue()[turn1_len:]
            self.assertIn("Pensando...", turn2_output)
            self.assertIn("\x1b[2K", turn2_output)

    def test_spinner_duplicate_start_is_noop(self) -> None:
        u = _rich_ui()
        spinner = ui.Spinner(u)
        real_sleep = time.sleep
        with mock.patch("ui.time.sleep", lambda _s: real_sleep(0.001)):
            spinner.start()
            first_thread = spinner._thread
            self.assertIsNotNone(first_thread)
            spinner.start()
            self.assertIs(spinner._thread, first_thread)
            spinner.stop()
            self.assertIsNone(spinner._thread)


class TestCliFlags(unittest.TestCase):
    def test_parse_args_theme_and_plain(self) -> None:
        args = main.parse_args([])
        self.assertIsNone(args.theme)
        self.assertFalse(args.plain)
        args = main.parse_args(["--theme", "light", "--plain"])
        self.assertEqual(args.theme, "light")
        self.assertTrue(args.plain)
        self.assertTrue(main.parse_args(["--no-color"]).plain)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main.parse_args(["--theme", "neon"])

    def test_load_ui_module_falls_back_to_sibling_file(self) -> None:
        original = sys.modules.get("ui")
        try:
            with mock.patch("main.importlib.import_module", side_effect=ModuleNotFoundError("No module named 'ui'")):
                loaded = main._load_ui_module()
            self.assertEqual(pathlib.Path(loaded.__file__).resolve(), pathlib.Path(ui.__file__).resolve())
            self.assertTrue(callable(getattr(loaded, "build_ui", None)))
            self.assertTrue(callable(getattr(loaded, "Spinner", None)))
        finally:
            if original is not None:
                sys.modules["ui"] = original
            else:
                sys.modules.pop("ui", None)


if __name__ == "__main__":
    unittest.main()
