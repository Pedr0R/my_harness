"""Identidade visual do myhns no terminal (stdlib puro).

Esta camada só decide *como* mostrar as coisas. Em streams não-TTY, com ``NO_COLOR``
ou ``--plain`` o ``TerminalUI`` fica em modo ``plain`` (``rich`` é ``False``) e o
chamador mantém a saída textual legada, sem nenhum escape ANSI.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, TextIO

THEME_NAMES = ("dark", "light", "colorblind", "ansi", "plain")
DEFAULT_THEME = "dark"

MIN_CARD_WIDTH = 70
MAX_CARD_WIDTH = 96

_ESC = "\x1b"
_RESET = f"{_ESC}[0m"
_BOLD = f"{_ESC}[1m"

# ----------------------------------------------------------------------------
# Capacidades do terminal
# ----------------------------------------------------------------------------

COLOR_NONE = "none"
COLOR_ANSI16 = "ansi16"
COLOR_ANSI256 = "ansi256"
COLOR_TRUECOLOR = "truecolor"


@dataclass(frozen=True)
class TerminalCapabilities:
    is_tty: bool = False
    color_level: str = COLOR_NONE
    unicode_supported: bool = False
    width: int = 80

    @classmethod
    def detect(
        cls,
        stream: TextIO | None = None,
        env: Mapping[str, str] | None = None,
        *,
        plain: bool = False,
    ) -> TerminalCapabilities:
        stream = stream if stream is not None else sys.stdout
        env = os.environ if env is None else env

        isatty = getattr(stream, "isatty", None)
        is_tty = bool(callable(isatty) and isatty())

        encoding = (getattr(stream, "encoding", None) or "").lower().replace("_", "-")
        unicode_ok = "utf" in encoding

        term = env.get("TERM", "")
        force = env.get("FORCE_COLOR", "")
        disabled = (
            plain
            or "NO_COLOR" in env
            or bool(env.get("MYHNS_NO_COLOR"))
            or term == "dumb"
            or force == "0"
        )
        if disabled:
            level = COLOR_NONE
        elif not is_tty and not force:
            level = COLOR_NONE
        else:
            colorterm = env.get("COLORTERM", "").lower()
            if colorterm in ("truecolor", "24bit") or env.get("WT_SESSION"):
                level = COLOR_TRUECOLOR
            elif "256" in term:
                level = COLOR_ANSI256
            elif is_tty and os.name == "nt":
                level = COLOR_TRUECOLOR
            else:
                level = COLOR_ANSI16

        columns = shutil.get_terminal_size((80, 24)).columns
        return cls(is_tty=is_tty, color_level=level, unicode_supported=unicode_ok, width=columns)


_vt_enabled = False


def enable_windows_vt() -> bool:
    """Habilita ENABLE_VIRTUAL_TERMINAL_PROCESSING no console do Windows (idempotente)."""
    global _vt_enabled
    if _vt_enabled:
        return True
    if os.name != "nt":
        return False
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        if not kernel32.SetConsoleMode(handle, mode.value | 0x0004):
            return False
    except Exception:
        return False
    _vt_enabled = True
    return True


# ----------------------------------------------------------------------------
# Temas
# ----------------------------------------------------------------------------

# Cada token é um hex ("#rrggbb") ou um código SGR inteiro (tema ``ansi``).


@dataclass(frozen=True)
class Theme:
    name: str
    palette: Mapping[str, Any]
    bg_add: str | None = None
    bg_del: str | None = None


_LILAC_DARK = {
    "brand": "#C4B5FD",
    "brand_deep": "#A78BFA",
    "accent": "#F0ABFC",
    "text": "#E5E7EB",
    "muted": "#7C7394",
    "success": "#86EFAC",
    "info": "#93C5FD",
    "warning": "#FDE68A",
    "error": "#FDA4AF",
}

_LILAC_LIGHT = {
    "brand": "#6D28D9",
    "brand_deep": "#7C3AED",
    "accent": "#9333EA",
    "text": "#1F2937",
    "muted": "#475569",
    "success": "#15803D",
    "info": "#1D4ED8",
    "warning": "#B45309",
    "error": "#B91C1C",
}

_COLORBLIND = {
    "brand": "#A5B4FC",
    "brand_deep": "#818CF8",
    "accent": "#FDBA74",
    "text": "#E5E7EB",
    "muted": "#8B8FA3",
    "success": "#7DD3FC",
    "info": "#A5B4FC",
    "warning": "#FDBA74",
    "error": "#F9A8D4",
}

_ANSI = {
    "brand": 95,
    "brand_deep": 35,
    "accent": 95,
    "text": 39,
    "muted": 90,
    "success": 32,
    "info": 36,
    "warning": 33,
    "error": 31,
}

THEMES: dict[str, Theme] = {
    "dark": Theme("dark", _LILAC_DARK, bg_add="#142B23", bg_del="#311824"),
    "light": Theme("light", _LILAC_LIGHT, bg_add="#DCFCE7", bg_del="#FEE2E2"),
    "colorblind": Theme("colorblind", _COLORBLIND, bg_add="#0C2A3D", bg_del="#3D1A2E"),
    "ansi": Theme("ansi", _ANSI),
    "plain": Theme("plain", {}),
}


def resolve_theme_name(name: str | None) -> str:
    candidate = (name or "").strip().lower()
    return candidate if candidate in THEMES else DEFAULT_THEME


def default_config_path(home_dir: pathlib.Path | None = None) -> pathlib.Path:
    base = pathlib.Path(home_dir) if home_dir is not None else pathlib.Path.home()
    return base / ".myhns" / "config.json"


def load_theme_preference(config_path: pathlib.Path | None = None) -> str | None:
    """Lê o tema salvo; devolve ``None`` se ausente, ilegível ou inválido."""
    path = config_path or default_config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("theme")
    return value if isinstance(value, str) and value in THEMES else None


def save_theme_preference(name: str, config_path: pathlib.Path | None = None) -> bool:
    """Persiste o tema preservando outras chaves; devolve ``False`` em caso de falha."""
    if name not in THEMES:
        return False
    path = config_path or default_config_path()
    data: dict[str, Any] = {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, ValueError):
        pass
    data["theme"] = name
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        return False
    return True


# ----------------------------------------------------------------------------
# Utilitários de texto
# ----------------------------------------------------------------------------


def strip_ansi(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == _ESC and i + 1 < len(text) and text[i + 1] == "[":
            i += 2
            while i < len(text) and not ("@" <= text[i] <= "~"):
                i += 1
            i += 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_width(text: str) -> int:
    return sum(_char_width(ch) for ch in strip_ansi(text))


def truncate(text: str, max_width: int, ellipsis: str = "…") -> str:
    """Trunca texto *sem* ANSI à largura visível ``max_width``."""
    if max_width <= 0:
        return ""
    if display_width(text) <= max_width:
        return text
    budget = max_width - display_width(ellipsis)
    out: list[str] = []
    used = 0
    for ch in text:
        w = _char_width(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "".join(out) + ellipsis


def pad_to(text: str, width: int) -> str:
    return text + " " * max(0, width - display_width(text))


def shorten_path(path: str, max_width: int) -> str:
    """Troca o home por ``~`` e trunca pelo começo mantendo o final do caminho."""
    home = str(pathlib.Path.home())
    text = path
    if home and text.lower().startswith(home.lower()):
        text = "~" + text[len(home):]
    if display_width(text) <= max_width:
        return text
    return "…" + text[-(max_width - 1):] if max_width > 1 else text[:max_width]


_UNICODE_GLYPHS = {
    "brand": "◈",
    "prompt": "❯",
    "run": "▸",
    "ok": "✓",
    "fail": "✕",
    "warn": "▲",
    "dot": "●",
    "sep": "·",
    "mid": "├─",
    "end": "└─",
    "h": "─",
    "v": "│",
    "tl": "╭",
    "tr": "╮",
    "bl": "╰",
    "br": "╯",
    "lt": "├",
    "rt": "┤",
    "tt": "┬",
    "bt": "┴",
    "ellipsis": "…",
    "spinner": "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏",
}

_ASCII_GLYPHS = {
    "brand": "<>",
    "prompt": ">",
    "run": ">",
    "ok": "+",
    "fail": "x",
    "warn": "!",
    "dot": "*",
    "sep": "|",
    "mid": "|-",
    "end": "`-",
    "h": "-",
    "v": "|",
    "tl": "+",
    "tr": "+",
    "bl": "+",
    "br": "+",
    "lt": "+",
    "rt": "+",
    "tt": "+",
    "bt": "+",
    "ellipsis": "...",
    "spinner": "|/-\\",
}

# Mascote "Rig" (11 colunas). Linha 0 é a antena (accent); o resto é o chassi (brand).
_RIG = (
    "     ▄     ",
    "  ▄█████▄  ",
    " ▐█ ▀ ▀ █▌ ",
    "  ███████  ",
    "  ▀█   █▀  ",
)
_RIG_ASCII = (
    "     !     ",
    "   .---.   ",
    "  |[o o]|  ",
    "  |_____|  ",
    "   |   |   ",
)
_RIG_WIDTH = 11
_RIG_COLUMN = 15


# ----------------------------------------------------------------------------
# TerminalUI
# ----------------------------------------------------------------------------


def _hex_rgb(spec: str) -> tuple[int, int, int]:
    value = spec.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _to_ansi256(r: int, g: int, b: int) -> int:
    if r == g == b:
        if r < 8:
            return 16
        if r > 248:
            return 231
        return round((r - 8) / 247 * 24) + 232
    return 16 + 36 * round(r / 255 * 5) + 6 * round(g / 255 * 5) + round(b / 255 * 5)


_ANSI16_FALLBACK = {
    "brand": 95,
    "brand_deep": 35,
    "accent": 95,
    "text": 39,
    "muted": 90,
    "success": 32,
    "info": 36,
    "warning": 33,
    "error": 31,
}


class TerminalUI:
    """Renderização de cartões, trilha de ferramentas e prompts do myhns."""

    def __init__(
        self,
        stream: TextIO | None = None,
        theme: str | Theme = DEFAULT_THEME,
        capabilities: TerminalCapabilities | None = None,
    ) -> None:
        self.stream: TextIO = stream if stream is not None else sys.stdout
        self.capabilities = capabilities or TerminalCapabilities.detect(self.stream)
        self.theme: Theme = theme if isinstance(theme, Theme) else THEMES[resolve_theme_name(theme)]

    # -- estado -----------------------------------------------------------

    @property
    def rich(self) -> bool:
        """``True`` quando a identidade visual completa deve ser usada."""
        return self.theme.name != "plain" and self.capabilities.is_tty

    @property
    def colors(self) -> bool:
        return self.rich and self.capabilities.color_level != COLOR_NONE

    @property
    def glyphs(self) -> Mapping[str, str]:
        return _UNICODE_GLYPHS if self.capabilities.unicode_supported else _ASCII_GLYPHS

    @property
    def width(self) -> int:
        return max(20, min(self.capabilities.width, MAX_CARD_WIDTH))

    def set_theme(self, name: str) -> str:
        resolved = resolve_theme_name(name)
        self.theme = THEMES[resolved]
        return resolved

    @staticmethod
    def shorten(path: str, max_width: int) -> str:
        return shorten_path(path, max_width)

    # -- estilo -----------------------------------------------------------

    def _sgr(self, spec: Any, background: bool = False) -> str:
        level = self.capabilities.color_level
        if isinstance(spec, int):
            return f"{_ESC}[{spec + 10 if background else spec}m"
        r, g, b = _hex_rgb(spec)
        base = 48 if background else 38
        if level == COLOR_TRUECOLOR:
            return f"{_ESC}[{base};2;{r};{g};{b}m"
        if level == COLOR_ANSI256:
            return f"{_ESC}[{base};5;{_to_ansi256(r, g, b)}m"
        return ""

    def paint(self, text: str, token: str, *, bold: bool = False, bg: str | None = None) -> str:
        if not self.colors or not text:
            return text
        spec = self.theme.palette.get(token)
        if spec is None:
            return text
        if self.capabilities.color_level == COLOR_ANSI16 and not isinstance(spec, int):
            spec = _ANSI16_FALLBACK.get(token, 39)
        prefix = (_BOLD if bold else "") + self._sgr(spec)
        if bg:
            bg_spec = getattr(self.theme, bg, None)
            if bg_spec and self.capabilities.color_level != COLOR_ANSI16:
                prefix += self._sgr(bg_spec, background=True)
        return f"{prefix}{text}{_RESET}"

    # -- primitivas -------------------------------------------------------

    def divider(self, width: int | None = None) -> str:
        line = self.glyphs["h"] * (width or self.width)
        return self.paint(line, "muted")

    def box(
        self,
        title: str,
        rows: list[str],
        *,
        width: int | None = None,
        title_token: str = "brand",
        border_token: str = "muted",
        sections: set[int] | None = None,
    ) -> str:
        """Desenha um cartão. ``rows`` pode ter ANSI; ``sections`` marca linhas '─' antes do índice."""
        g = self.glyphs
        total = max(24, width or self.width)
        inner = total - 2

        def border(text: str) -> str:
            return self.paint(text, border_token)

        head_plain = f"{g['h']} {title} "
        head = border(f"{g['tl']}{g['h']} ") + self.paint(title, title_token, bold=True) + border(" ")
        fill = max(0, inner - display_width(head_plain))
        lines = [head + border(g["h"] * fill + g["tr"])]
        for index, row in enumerate(rows):
            if sections and index in sections:
                lines.append(border(g["lt"] + g["h"] * inner + g["rt"]))
            clipped = row if display_width(row) <= inner - 2 else truncate(strip_ansi(row), inner - 2)
            lines.append(border(g["v"]) + " " + pad_to(clipped, inner - 2) + " " + border(g["v"]))
        lines.append(border(g["bl"] + g["h"] * inner + g["br"]))
        return "\n".join(lines)

    def kv_row(self, label: str, value: str, label_width: int = 11, value_token: str = "text") -> str:
        return self.paint(pad_to(label, label_width), "brand_deep") + self.paint(value, value_token)

    # -- banner (Tela C) --------------------------------------------------

    def render_banner(
        self,
        version: str,
        info: list[tuple[str, str]],
        hint: str,
        *,
        notes: list[str] | None = None,
    ) -> str:
        """Card de abertura em duas colunas (>= 70 cols) ou empilhado em uma coluna."""
        g = self.glyphs
        total = self.width
        title = f"{g['brand']} myhns"
        subtitle = f"v{version} {g['sep']} SWE-Agent CLI"
        stacked = total < MIN_CARD_WIDTH
        label_w = max((display_width(label) for label, _ in info), default=8) + 2
        notes = notes or []

        if stacked:
            inner = total - 4
            rows = [self.kv_row(label, truncate(value, max(4, inner - label_w)), label_w) for label, value in info]
            rows.extend(self.paint(note, "warning") for note in notes)
            rows.append(self.paint(truncate(hint, inner), "muted"))
            return self.box(f"{title} {g['sep']} {subtitle}", rows, width=total, sections={len(rows) - 1})

        rig = _RIG if self.capabilities.unicode_supported else _RIG_ASCII
        left_pad = (_RIG_COLUMN - _RIG_WIDTH) // 2
        right_w = total - 2 - _RIG_COLUMN - 1 - 2  # bordas, coluna do rig, separador e margens
        body: list[tuple[str, str]] = []
        for i in range(max(len(rig), len(info))):
            art = rig[i] if i < len(rig) else " " * _RIG_WIDTH
            art_token = "accent" if i == 0 else "brand"
            left = " " * left_pad + self.paint(art, art_token) + " " * (_RIG_COLUMN - left_pad - _RIG_WIDTH)
            if i < len(info):
                label, value = info[i]
                right = self.kv_row(label, truncate(value, max(4, right_w - label_w)), label_w)
            else:
                right = ""
            body.append((left, right))

        return self._render_two_column(title, subtitle, body, notes, hint, total)

    def _render_two_column(
        self,
        title: str,
        subtitle: str,
        body: list[tuple[str, str]],
        notes: list[str],
        hint: str,
        total: int,
    ) -> str:
        g = self.glyphs
        inner = total - 2
        right_w = inner - _RIG_COLUMN - 1

        def border(text: str) -> str:
            return self.paint(text, "muted")

        top_left = f"{g['h']} {title} "
        top_right = f"{g['h']} {subtitle} "
        left_fill = max(0, _RIG_COLUMN - display_width(top_left))
        right_fill = max(0, right_w - display_width(top_right))
        lines = [
            border(g["tl"] + g["h"] + " ")
            + self.paint(title, "brand", bold=True)
            + border(" " + g["h"] * left_fill + g["tt"] + g["h"] + " ")
            + self.paint(subtitle, "brand_deep")
            + border(" " + g["h"] * right_fill + g["tr"])
        ]
        for left, right in body:
            cell = pad_to(right, right_w - 1)
            lines.append(border(g["v"]) + left + border(g["v"]) + " " + cell + border(g["v"]))
        lines.append(border(g["lt"] + g["h"] * _RIG_COLUMN + g["bt"] + g["h"] * right_w + g["rt"]))
        for note in notes:
            lines.append(border(g["v"]) + " " + pad_to(self.paint(truncate(note, inner - 2), "warning"), inner - 2)
                         + " " + border(g["v"]))
        lines.append(
            border(g["v"]) + " " + pad_to(self.paint(truncate(hint, inner - 2), "muted"), inner - 2)
            + " " + border(g["v"])
        )
        lines.append(border(g["bl"] + g["h"] * inner + g["br"]))
        return "\n".join(lines)

    # -- prompt e rodapé de turno ----------------------------------------

    def format_prompt(self) -> str:
        return self.paint(self.glyphs["prompt"], "accent", bold=True) + " "

    def render_turn_footer(self, turns: int, cost: float, checkpoint_ready: bool = False) -> str:
        g = self.glyphs
        parts = [f"{turns} turnos", f"${cost:.4f}"]
        if checkpoint_ready:
            parts.append("checkpoint pronto (/undo para reverter)")
        return "  " + self.paint(f" {g['sep']} ".join(parts), "muted")

    def response_header(self, agent_name: str | None = None) -> str:
        label = f"myhns {self.glyphs['sep']} {agent_name}" if agent_name else "myhns"
        return self.paint(f"{self.glyphs['brand']} {label}", "brand", bold=True)

    # -- ferramentas ------------------------------------------------------

    def render_tool_start(self, name: str, summary: str = "", agent_name: str | None = None) -> str:
        g = self.glyphs
        who = self.paint(f"[{agent_name}] ", "brand_deep") if agent_name else ""
        detail = self.paint(summary, "muted") if summary else ""
        return f"  {self.paint(g['mid'], 'muted')} {self.paint(g['run'], 'info')} {who}{pad_to(name, 15)}{detail}"

    def render_tool_end(self, name: str, preview: str, failed: bool = False, agent_name: str | None = None) -> str:
        g = self.glyphs
        mark = self.paint(g["fail"], "error") if failed else self.paint(g["ok"], "success")
        who = self.paint(f"[{agent_name}] ", "brand_deep") if agent_name else ""
        return (
            f"  {self.paint(g['mid'], 'muted')} {mark} {who}{pad_to(name, 15)}"
            f"{self.paint(preview, 'error' if failed else 'muted')}"
        )

    # -- aprovação HitL ---------------------------------------------------

    def render_approval_card(self, tool_name: str, args: Mapping[str, Any]) -> str:
        g = self.glyphs
        width = self.width
        inner = width - 4
        value_w = max(10, inner - 12)

        def one_line(value: Any) -> str:
            return str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")

        rows = [self.kv_row("Ferramenta", tool_name, value_token="text")]
        if tool_name == "bash":
            rows.append(self.kv_row("Comando", truncate(one_line(args.get("cmd", "")), value_w)))
        elif tool_name == "write_file":
            content = args.get("content", "")
            size = len(content) if isinstance(content, str) else len(str(content))
            rows.append(self.kv_row("Arquivo", truncate(one_line(args.get("path", "")), value_w)))
            rows.append(self.kv_row("Tamanho", f"{size} chars"))
        elif tool_name == "search_replace":
            rows.append(self.kv_row("Arquivo", truncate(one_line(args.get("path", "")), value_w)))
            old = one_line(args.get("search", ""))
            new = one_line(args.get("replace", ""))
            rows.append(self.kv_row("Preview", self.paint("- " + truncate(old, value_w - 2), "error", bg="bg_del")))
            rows.append(self.kv_row("", self.paint("+ " + truncate(new, value_w - 2), "success", bg="bg_add")))
        elif tool_name == "apply_patch":
            raw_patch = args.get("patch", "")
            patch_str = raw_patch if isinstance(raw_patch, str) else str(raw_patch)
            from guardrails.secrets_redaction import SecretsRedactionGuardrail
            from tools.patch import preview_patch_lines, summarize_patch

            summaries = summarize_patch(patch_str)
            if not summaries:
                rows.append(self.kv_row("Patch", f"{len(patch_str)} chars (diff inválido)"))
            else:
                total_add = sum(s.added for s in summaries)
                total_del = sum(s.removed for s in summaries)
                noun = "arquivo" if len(summaries) == 1 else "arquivos"
                rows.append(self.kv_row("Arquivos", f"{len(summaries)} {noun} (+{total_add}/-{total_del})"))
                kind_tags = {"create": "A", "edit": "M", "delete": "D", "rename": "R"}
                kind_tokens = {"create": "success", "edit": "info", "delete": "error", "rename": "warning"}
                max_files = 10
                for item in summaries[:max_files]:
                    tag = kind_tags.get(item.kind, "?")
                    token = kind_tokens.get(item.kind, "text")
                    stats_plain = f" (+{item.added}/-{item.removed})"
                    path_text = f"{item.old_path} -> {item.path}" if item.old_path else item.path
                    short_path = shorten_path(one_line(path_text), max(8, value_w - len(stats_plain) - 2))
                    entry = (
                        self.paint(tag, token, bold=True)
                        + " "
                        + self.paint(short_path, "text")
                        + self.paint(f" (+{item.added}", "success")
                        + self.paint("/", "muted")
                        + self.paint(f"-{item.removed})", "error")
                    )
                    rows.append(self.kv_row("", entry))
                if len(summaries) > max_files:
                    extra = len(summaries) - max_files
                    rows.append(self.kv_row("", self.paint(f"... e mais {extra} arquivo(s)", "muted")))

                redactor = SecretsRedactionGuardrail()
                preview_items, omitted = preview_patch_lines(patch_str, max_lines=6)
                for idx_p, (sign, text) in enumerate(preview_items):
                    safe_text = one_line(redactor.sanitize_output("apply_patch", text))
                    label = "Preview" if idx_p == 0 else ""
                    if sign == "-":
                        styled = self.paint("- " + truncate(safe_text, max(4, value_w - 2)), "error", bg="bg_del")
                    else:
                        styled = self.paint("+ " + truncate(safe_text, max(4, value_w - 2)), "success", bg="bg_add")
                    rows.append(self.kv_row(label, styled))
                if omitted > 0:
                    rows.append(self.kv_row("", self.paint(f"... (+{omitted} linhas)", "muted")))
        else:
            summary = ", ".join(f"{k}={one_line(v)}" for k, v in args.items())
            rows.append(self.kv_row("Argumentos", truncate(summary, value_w)))
        confirm = "[s]im  [n]ão  [a]sempre"
        if width >= MIN_CARD_WIDTH:
            confirm = "[s] sim   [n] não (padrão)   [a] aprovar na sessão"
        rows.append(self.kv_row("Confirmar?", confirm, value_token="warning"))
        return self.box(
            f"{g['warn']} Aprovação necessária",
            rows,
            title_token="warning",
            border_token="warning",
            sections={len(rows) - 1},
        )

    # -- mensagens de estado ---------------------------------------------

    def status(self, kind: str, text: str) -> str:
        g = self.glyphs
        mark, token = {
            "ok": (g["ok"], "success"),
            "error": (g["fail"], "error"),
            "warn": (g["warn"], "warning"),
            "info": (g["run"], "info"),
        }.get(kind, (g["run"], "info"))
        return f"{self.paint(mark, token)} {self.paint(text, 'text')}"

    def panel(self, title: str, rows: list[str], *, token: str = "brand") -> str:
        return self.box(f"{self.glyphs['brand']} {title}", rows, title_token=token)

    def render_theme_preview(self, active: str) -> str:
        check = "✓" if self.capabilities.unicode_supported else "*"
        rows = []
        for name in THEME_NAMES:
            marker = self.paint(check, "success") if name == active else " "
            rows.append(f"{marker} {name}")
        diff_idx = len(rows)
        rows.append(self.paint("- print('=' * 60)", "error", bg="bg_del"))
        rows.append(self.paint("+ ui.render_banner(...)", "success", bg="bg_add"))
        rows.append(self.paint("Use /theme <nome> para trocar.", "muted"))
        return self.box(f"{self.glyphs['brand']} Temas", rows, sections={diff_idx, len(rows) - 1})

    def write(self, text: str = "", end: str = "\n") -> None:
        self.stream.write(text + end)
        self.stream.flush()


class Spinner:
    """Indicador 'Pensando...' em thread leve; só atua em TTY com identidade rica."""

    def __init__(self, ui: TerminalUI, label: str = "Pensando...") -> None:
        self._ui = ui
        self._label = label
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False

    def start(self) -> None:
        if not self._ui.rich or self._thread is not None:
            return
        self._stop.clear()
        self._active = True
        self._thread = threading.Thread(target=self._run, name="myhns-spinner", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        frames = self._ui.glyphs["spinner"]
        index = 0
        stream = self._ui.stream
        while not self._stop.is_set():
            frame = frames[index % len(frames)]
            stream.write(f"\r  {self._ui.paint(frame, 'info')} {self._ui.paint(self._label, 'muted')}")
            stream.flush()
            index += 1
            time.sleep(0.08)

    def stop(self) -> None:
        if not self._active:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        self._ui.stream.write(f"\r{_ESC}[2K")
        self._ui.stream.flush()
        self._active = False
        self._thread = None


def build_ui(
    stream: TextIO | None = None,
    *,
    theme: str | None = None,
    plain: bool = False,
    config_path: pathlib.Path | None = None,
    env: Mapping[str, str] | None = None,
) -> TerminalUI:
    """Cria o ``TerminalUI`` aplicando a precedência: --plain > --theme > config > padrão."""
    caps = TerminalCapabilities.detect(stream, env, plain=plain)
    if caps.is_tty and caps.color_level != COLOR_NONE:
        enable_windows_vt()
    if plain or caps.color_level == COLOR_NONE:
        name = "plain"
    elif theme:
        name = resolve_theme_name(theme)
    else:
        name = resolve_theme_name(load_theme_preference(config_path))
    return TerminalUI(stream, name, caps)


__all__ = [
    "DEFAULT_THEME",
    "Spinner",
    "TerminalCapabilities",
    "TerminalUI",
    "THEMES",
    "THEME_NAMES",
    "build_ui",
    "display_width",
    "load_theme_preference",
    "save_theme_preference",
    "shorten_path",
    "strip_ansi",
    "truncate",
]
