"""Ferramenta atômica `apply_patch` para diffs unificados multi-arquivo."""

from __future__ import annotations

from dataclasses import dataclass
import os
import pathlib
import re
import tempfile

from tools.common import ToolSpec
from workspace import is_sensitive_path


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_GIT_METADATA_PREFIXES: tuple[str, ...] = (
    "index ",
    "old mode ",
    "new mode ",
    "new file mode ",
    "deleted file mode ",
    "similarity index ",
    "dissimilarity index ",
    "copy from ",
    "copy to ",
)
_MAX_LINE_OFFSET = 50
_MAX_FUZZ = 2


class PatchError(ValueError):
    """Erro estruturado ao validar ou aplicar um diff unificado."""


@dataclass(frozen=True)
class PatchHunk:
    """Bloco individual (`@@ ... @@`) pertencente a um arquivo do patch."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]
    old_no_newline: bool = False
    new_no_newline: bool = False
    header: str = ""


@dataclass(frozen=True)
class FilePatch:
    """Conjunto de alterações para um único arquivo dentro do patch."""

    old_path: str | None
    new_path: str | None
    hunks: tuple[PatchHunk, ...]

    @property
    def kind(self) -> str:
        if self.old_path is None:
            return "create"
        if self.new_path is None:
            return "delete"
        if self.old_path != self.new_path:
            return "rename"
        return "edit"

    @property
    def display_path(self) -> str:
        return self.new_path or self.old_path or ""


@dataclass(frozen=True)
class PlannedFileOp:
    """Operação validada e pré-calculada em memória antes da escrita em disco."""

    kind: str
    old_path: pathlib.Path | None
    new_path: pathlib.Path | None
    display_path: str
    new_bytes: bytes | None
    old_bytes: bytes | None
    added: int
    removed: int


@dataclass(frozen=True)
class PatchFileSummary:
    """Resumo compacto de alterações por arquivo para UI e prompts."""

    kind: str
    path: str
    old_path: str | None
    added: int
    removed: int
    hunks: int


def _unescape_c_quoted(raw: str) -> str:
    """Decodifica caminho entre aspas emitido pelo Git."""
    out: list[str] = []
    i = 1
    end = len(raw) - 1
    while i < end:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        i += 1
        if i >= end:
            raise PatchError(f"Caminho com escape incompleto no cabeçalho do diff: {raw!r}.")
        esc = raw[i]
        simple = {
            "a": "\a",
            "b": "\b",
            "f": "\f",
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "v": "\v",
            "\\": "\\",
            '"': '"',
        }.get(esc)
        if simple is not None:
            out.append(simple)
            i += 1
            continue
        if esc in "01234567":
            oct_digits = esc
            j = i + 1
            while j < end and len(oct_digits) < 3 and raw[j] in "01234567":
                oct_digits += raw[j]
                j += 1
            out.append(chr(int(oct_digits, 8)))
            i = j
            continue
        out.append(esc)
        i += 1
    return "".join(out)


def _parse_header_path(raw_segment: str) -> str:
    """Extrai o caminho de linhas `---`, `+++`, `rename from` ou `rename to`."""
    text = raw_segment.rstrip("\r")
    if text.startswith('"'):
        i = 1
        escaped = False
        closing = -1
        while i < len(text):
            ch = text[i]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                closing = i
                break
            i += 1
        if closing == -1:
            raise PatchError(f"Caminho entre aspas não fechado no cabeçalho do diff: {raw_segment!r}.")
        parsed = _unescape_c_quoted(text[: closing + 1])
    else:
        parsed = text.split("\t", 1)[0]
    if not parsed.strip():
        raise PatchError("Cabeçalho de arquivo vazio no diff.")
    return parsed


def _parse_diff_git_paths(rest: str) -> tuple[str | None, str | None]:
    """Extrai os caminhos de `diff --git <old> <new>` como fallback para blocos sem `---`/`+++`."""
    cleaned = rest.strip()
    if not cleaned:
        return None, None
    if cleaned.startswith('"'):
        parts: list[str] = []
        idx = 0
        while idx < len(cleaned) and len(parts) < 2:
            while idx < len(cleaned) and cleaned[idx] == " ":
                idx += 1
            if idx >= len(cleaned):
                break
            if cleaned[idx] == '"':
                j = idx + 1
                escaped = False
                while j < len(cleaned):
                    ch = cleaned[j]
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        j += 1
                        break
                    j += 1
                parts.append(_unescape_c_quoted(cleaned[idx:j]))
                idx = j
            else:
                nxt = cleaned.find(" ", idx)
                if nxt == -1:
                    parts.append(cleaned[idx:])
                    idx = len(cleaned)
                else:
                    parts.append(cleaned[idx:nxt])
                    idx = nxt
        if len(parts) == 2:
            return parts[0], parts[1]
        return None, None

    split_idx = cleaned.find(" b/")
    if split_idx != -1 and cleaned.startswith("a/"):
        return cleaned[:split_idx], cleaned[split_idx + 1 :]
    tokens = cleaned.split()
    if len(tokens) == 2:
        return tokens[0], tokens[1]
    return None, None


def _strip_git_prefixes(
    old_raw: str | None,
    new_raw: str | None,
    *,
    has_git_header: bool,
) -> tuple[str | None, str | None]:
    """Remove prefixos `a/` e `b/` de forma consistente e converte `/dev/null` em `None`."""
    old_val = None if old_raw is None or old_raw == "/dev/null" else old_raw
    new_val = None if new_raw is None or new_raw == "/dev/null" else new_raw

    if has_git_header:
        if old_val is not None and old_val.startswith("a/") and len(old_val) > 2:
            old_val = old_val[2:]
        if new_val is not None and new_val.startswith("b/") and len(new_val) > 2:
            new_val = new_val[2:]
        return old_val, new_val

    has_a = old_val is not None and old_val.startswith("a/") and len(old_val) > 2
    has_b = new_val is not None and new_val.startswith("b/") and len(new_val) > 2
    if (has_a and has_b) or (old_val is None and has_b) or (new_val is None and has_a):
        if old_val is not None:
            old_val = old_val[2:]
        if new_val is not None:
            new_val = new_val[2:]
    return old_val, new_val


def _parse_single_hunk(
    lines: list[str],
    idx: int,
    *,
    display_path: str,
    hunk_num: int,
) -> tuple[PatchHunk, int]:
    header = lines[idx]
    match = _HUNK_HEADER_RE.match(header)
    if match is None:
        raise PatchError(f"arquivo '{display_path}', hunk #{hunk_num}: cabeçalho inválido ({header!r}).")

    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    if old_count == 0 and new_count == 0:
        raise PatchError(
            f"arquivo '{display_path}', hunk #{hunk_num} ({header}): contagem vazia (-0/+0)."
        )

    idx += 1
    seen_old = 0
    seen_new = 0
    hunk_lines: list[str] = []
    old_no_newline = False
    new_no_newline = False
    last_tag: str | None = None

    def _apply_no_newline_marker() -> None:
        nonlocal old_no_newline, new_no_newline
        if last_tag in (" ", "-"):
            old_no_newline = True
        if last_tag in (" ", "+"):
            new_no_newline = True

    while seen_old < old_count or seen_new < new_count:
        if idx >= len(lines):
            raise PatchError(
                f"arquivo '{display_path}', hunk #{hunk_num} ({header}): "
                f"hunk truncado (esperado -{old_count}/+{new_count}, encontrado -{seen_old}/+{seen_new})."
            )
        raw_line = lines[idx]
        if raw_line == r"\ No newline at end of file":
            _apply_no_newline_marker()
            idx += 1
            continue

        if raw_line == "" and seen_old < old_count and seen_new < new_count:
            raw_line = " "

        if not raw_line or raw_line[0] not in (" ", "-", "+"):
            raise PatchError(
                f"arquivo '{display_path}', hunk #{hunk_num} ({header}): "
                f"linha inesperada no corpo do hunk ({raw_line!r})."
            )

        tag = raw_line[0]
        if tag == " ":
            seen_old += 1
            seen_new += 1
        elif tag == "-":
            seen_old += 1
        else:
            seen_new += 1

        if seen_old > old_count or seen_new > new_count:
            raise PatchError(
                f"arquivo '{display_path}', hunk #{hunk_num} ({header}): "
                f"excesso de linhas no hunk (esperado -{old_count}/+{new_count})."
            )

        hunk_lines.append(raw_line)
        last_tag = tag
        idx += 1

    if idx < len(lines) and lines[idx] == r"\ No newline at end of file":
        _apply_no_newline_marker()
        idx += 1

    return (
        PatchHunk(
            old_start=old_start,
            old_count=old_count,
            new_start=new_start,
            new_count=new_count,
            lines=tuple(hunk_lines),
            old_no_newline=old_no_newline,
            new_no_newline=new_no_newline,
            header=header,
        ),
        idx,
    )


def _path_identity_key(path_str: str) -> str:
    norm = path_str.replace("\\", "/")
    return norm.lower() if os.name == "nt" else norm


def parse_unified_diff(patch: str) -> list[FilePatch]:
    """Analisa um diff unificado multi-arquivo retornando uma lista validada de `FilePatch`."""
    if not isinstance(patch, str) or not patch.strip():
        raise PatchError("Patch vazio ou inválido.")

    normalized = patch.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if normalized.endswith("\n") and lines and lines[-1] == "":
        lines.pop()

    patches: list[FilePatch] = []
    idx = 0
    n = len(lines)

    has_git_header = False
    git_old: str | None = None
    git_new: str | None = None
    git_mode_kind: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    old_raw: str | None = None
    new_raw: str | None = None
    saw_headers = False
    hunks: list[PatchHunk] = []

    def _reset_file_state() -> None:
        nonlocal has_git_header, git_old, git_new, git_mode_kind
        nonlocal rename_from, rename_to, old_raw, new_raw, saw_headers, hunks
        has_git_header = False
        git_old = None
        git_new = None
        git_mode_kind = None
        rename_from = None
        rename_to = None
        old_raw = None
        new_raw = None
        saw_headers = False
        hunks = []

    def _flush_current_file() -> None:
        if not saw_headers and not has_git_header:
            return
        if saw_headers:
            old_path, new_path = _strip_git_prefixes(
                old_raw,
                new_raw,
                has_git_header=has_git_header,
            )
        elif rename_from is not None and rename_to is not None:
            old_path, new_path = rename_from, rename_to
        elif git_mode_kind == "create" and git_new is not None:
            _, new_path = _strip_git_prefixes(None, git_new, has_git_header=True)
            old_path = None
        elif git_mode_kind == "delete" and git_old is not None:
            old_path, _ = _strip_git_prefixes(git_old, None, has_git_header=True)
            new_path = None
        else:
            raise PatchError("Bloco de diff sem cabeçalhos `---` e `+++`.")

        if old_path is None and new_path is None:
            raise PatchError("Bloco de diff inválido com `/dev/null` em ambos os lados.")

        fp = FilePatch(old_path=old_path, new_path=new_path, hunks=tuple(hunks))
        if fp.kind == "edit" and not fp.hunks:
            raise PatchError(f"arquivo '{fp.display_path}': bloco de edição sem nenhum hunk `@@`.")
        patches.append(fp)
        _reset_file_state()

    while idx < n:
        line = lines[idx]

        if line.startswith("Binary files ") and line.endswith(" differ"):
            raise PatchError(f"Patch binário não suportado ({line}).")
        if line == "GIT binary patch":
            raise PatchError("Patch binário (GIT binary patch) não suportado.")

        if line.startswith("diff --git "):
            _flush_current_file()
            has_git_header = True
            git_old, git_new = _parse_diff_git_paths(line[len("diff --git ") :])
            idx += 1
            continue

        if line.startswith("new file mode "):
            git_mode_kind = "create"
            idx += 1
            continue
        if line.startswith("deleted file mode "):
            git_mode_kind = "delete"
            idx += 1
            continue
        if line.startswith("rename from "):
            rename_from = _parse_header_path(line[len("rename from ") :])
            idx += 1
            continue
        if line.startswith("rename to "):
            rename_to = _parse_header_path(line[len("rename to ") :])
            idx += 1
            continue
        if line.startswith(_GIT_METADATA_PREFIXES):
            idx += 1
            continue

        if line.startswith("--- "):
            if saw_headers:
                _flush_current_file()
            old_raw = _parse_header_path(line[4:])
            if idx + 1 >= n or not lines[idx + 1].startswith("+++ "):
                raise PatchError(f"Cabeçalho `--- {old_raw}` sem linha `+++` correspondente.")
            new_raw = _parse_header_path(lines[idx + 1][4:])
            saw_headers = True
            idx += 2
            continue

        if line.startswith("+++ "):
            raise PatchError(f"Cabeçalho `+++` sem linha `---` anterior ({line!r}).")

        if line.startswith("@@ "):
            if not saw_headers:
                raise PatchError(f"Hunk `@@` encontrado antes dos cabeçalhos `---`/`+++` ({line!r}).")
            display = _strip_git_prefixes(old_raw, new_raw, has_git_header=has_git_header)
            display_name = display[1] or display[0] or "<desconhecido>"
            hunk, idx = _parse_single_hunk(
                lines,
                idx,
                display_path=display_name,
                hunk_num=len(hunks) + 1,
            )
            hunks.append(hunk)
            continue

        if not line.strip() and not saw_headers and not has_git_header:
            idx += 1
            continue

        raise PatchError(f"Linha inesperada no diff: {line!r}.")

    _flush_current_file()

    if not patches:
        raise PatchError("Nenhum arquivo encontrado no patch.")

    seen_targets: set[str] = set()
    for fp in patches:
        candidates = [fp.old_path, fp.new_path]
        unique_keys = {_path_identity_key(p) for p in candidates if p is not None}
        for key in unique_keys:
            if key in seen_targets:
                raise PatchError(f"Arquivo duplicado no mesmo patch: '{fp.display_path}'.")
        seen_targets.update(unique_keys)

    return patches


def extract_patch_paths(patch: str) -> list[str]:
    """Extrai caminhos deduplicados na ordem de aparição a partir de um diff válido."""
    file_patches = parse_unified_diff(patch)
    out: list[str] = []
    seen: set[str] = set()
    for fp in file_patches:
        for candidate in (fp.old_path, fp.new_path):
            if candidate is None:
                continue
            key = _path_identity_key(candidate)
            if key not in seen:
                seen.add(key)
                out.append(candidate)
    return out


def extract_raw_header_paths(patch: str) -> list[str]:
    """Scanner tolerante de cabeçalhos para bloquear caminhos inseguros mesmo em diffs malformados."""
    if not isinstance(patch, str):
        return []

    raw_paths: list[str] = []
    seen: set[str] = set()

    def _add(raw_val: str | None) -> None:
        if not raw_val or raw_val == "/dev/null":
            return
        cleaned = raw_val
        if cleaned.startswith(("a/", "b/")) and len(cleaned) > 2:
            cleaned = cleaned[2:]
        key = _path_identity_key(cleaned)
        if key not in seen:
            seen.add(key)
            raw_paths.append(cleaned)

    normalized = patch.replace("\r\n", "\n").replace("\r", "\n")
    for line in normalized.split("\n"):
        if line.startswith("--- ") or line.startswith("+++ "):
            try:
                _add(_parse_header_path(line[4:]))
            except PatchError:
                token = line[4:].split("\t", 1)[0].strip()
                _add(token)
        elif line.startswith("rename from "):
            try:
                _add(_parse_header_path(line[len("rename from ") :]))
            except PatchError:
                _add(line[len("rename from ") :].strip())
        elif line.startswith("rename to "):
            try:
                _add(_parse_header_path(line[len("rename to ") :]))
            except PatchError:
                _add(line[len("rename to ") :].strip())
        elif line.startswith("diff --git "):
            old_g, new_g = _parse_diff_git_paths(line[len("diff --git ") :])
            _add(old_g)
            _add(new_g)

    return raw_paths


def summarize_patch(patch: str) -> list[PatchFileSummary]:
    """Retorna resumos por arquivo ou lista vazia se o patch for inválido."""
    if not isinstance(patch, str) or not patch.strip():
        return []
    try:
        file_patches = parse_unified_diff(patch)
    except PatchError:
        return []

    summaries: list[PatchFileSummary] = []
    for fp in file_patches:
        added = sum(1 for h in fp.hunks for line in h.lines if line.startswith("+"))
        removed = sum(1 for h in fp.hunks for line in h.lines if line.startswith("-"))
        summaries.append(
            PatchFileSummary(
                kind=fp.kind,
                path=fp.display_path,
                old_path=fp.old_path if fp.kind == "rename" else None,
                added=added,
                removed=removed,
                hunks=len(fp.hunks),
            )
        )
    return summaries


def preview_patch_lines(patch: str, max_lines: int = 6) -> tuple[list[tuple[str, str]], int]:
    """Extrai até `max_lines` linhas alteradas (`-`/`+`) e conta as omitidas."""
    if not isinstance(patch, str) or not patch.strip():
        return [], 0
    try:
        file_patches = parse_unified_diff(patch)
    except PatchError:
        return [], 0

    changed: list[tuple[str, str]] = []
    for fp in file_patches:
        for hunk in fp.hunks:
            for entry in hunk.lines:
                if entry.startswith(("-", "+")):
                    changed.append((entry[0], entry[1:]))

    if len(changed) <= max_lines:
        return changed, 0
    return changed[:max_lines], len(changed) - max_lines


def resolve_safe_patch_path(raw_path: str, root: pathlib.Path) -> pathlib.Path:
    """Resolve e valida um caminho de patch contra traversal, UNC, drives e caminhos sensíveis."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise PatchError("Blocked by path sandbox (invalid path).")

    posix = raw_path.replace("\\", "/")
    if posix.startswith("//"):
        raise PatchError("Blocked by path sandbox (outside workspace).")
    if os.name != "nt" and _DRIVE_PREFIX_RE.match(posix):
        raise PatchError("Blocked by path sandbox (outside workspace).")

    try:
        resolved = (root / pathlib.Path(posix)).resolve()
    except (OSError, ValueError) as exc:
        raise PatchError("Blocked by path sandbox (invalid path).") from exc

    if resolved == root:
        raise PatchError("Blocked by path sandbox (invalid path).")

    reason = is_sensitive_path(resolved, root)
    if reason is not None:
        raise PatchError(reason)

    return resolved


def _detect_newline_style(raw_text: str) -> str:
    crlf_count = raw_text.count("\r\n")
    lf_only_count = raw_text.count("\n") - crlf_count
    return "\r\n" if crlf_count > 0 and crlf_count >= lf_only_count else "\n"


def _split_content_lines(text: str) -> tuple[list[str], bool]:
    norm = text.replace("\r\n", "\n")
    if norm == "":
        return [], False
    trailing_nl = norm.endswith("\n")
    body = norm[:-1] if trailing_nl else norm
    return body.split("\n"), trailing_nl


def _fuzz_trim_pairs(lead_ctx: int, trail_ctx: int, fuzz_level: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    max_head = min(lead_ctx, fuzz_level)
    max_tail = min(trail_ctx, fuzz_level)
    for trim_head in range(max_head + 1):
        for trim_tail in range(max_tail + 1):
            if max(trim_head, trim_tail) == fuzz_level:
                pairs.append((trim_head, trim_tail))
    pairs.sort(key=lambda pair: (pair[0] + pair[1], pair[0], pair[1]))
    return pairs


def _match_hunk_slice(
    current: list[str],
    entries: list[tuple[str, str]],
    *,
    expected_base: int,
    min_pos: int,
    display_path: str,
    hunk_idx: int,
    header: str,
) -> tuple[int, list[str], list[str]]:
    old_seq = [text for tag, text in entries if tag in (" ", "-")]
    new_seq = [text for tag, text in entries if tag in (" ", "+")]

    if not old_seq:
        if min_pos <= expected_base <= len(current):
            return expected_base, old_seq, new_seq
        if expected_base == 1 and len(current) == 0 and min_pos == 0:
            return 0, old_seq, new_seq
        raise PatchError(
            f"arquivo '{display_path}', hunk #{hunk_idx} ({header}): "
            f"posição de inserção ({expected_base}) fora dos limites ({len(current)} linhas)."
        )

    def _matches_at(pos: int, slice_old: list[str]) -> bool:
        if pos < min_pos or pos + len(slice_old) > len(current):
            return False
        return current[pos : pos + len(slice_old)] == slice_old

    def _search_offsets(
        slice_old: list[str],
        center: int,
    ) -> list[int]:
        if _matches_at(center, slice_old):
            return [center]
        for dist in range(1, _MAX_LINE_OFFSET + 1):
            hits: list[int] = []
            for cand in (center + dist, center - dist):
                if _matches_at(cand, slice_old):
                    hits.append(cand)
            if hits:
                return hits
        return []

    hits = _search_offsets(old_seq, expected_base)
    if len(hits) > 1:
        raise PatchError(
            f"arquivo '{display_path}', hunk #{hunk_idx} ({header}): correspondência ambígua."
        )
    if len(hits) == 1:
        return hits[0], old_seq, new_seq

    lead_ctx = 0
    while lead_ctx < len(entries) and entries[lead_ctx][0] == " ":
        lead_ctx += 1
    trail_ctx = 0
    while trail_ctx < len(entries) - lead_ctx and entries[len(entries) - 1 - trail_ctx][0] == " ":
        trail_ctx += 1

    for fuzz in range(1, _MAX_FUZZ + 1):
        pairs = _fuzz_trim_pairs(lead_ctx, trail_ctx, fuzz)
        if not pairs:
            continue

        best_dist: int | None = None
        best_candidates: list[tuple[int, list[str], list[str]]] = []

        for trim_head, trim_tail in pairs:
            end_idx = len(entries) - trim_tail
            trimmed = entries[trim_head:end_idx]
            sub_old = [text for tag, text in trimmed if tag in (" ", "-")]
            if not sub_old:
                continue
            sub_new = [text for tag, text in trimmed if tag in (" ", "+")]
            center = expected_base + trim_head
            sub_hits = _search_offsets(sub_old, center)
            for pos in sub_hits:
                dist = abs(pos - center)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_candidates = [(pos, sub_old, sub_new)]
                elif dist == best_dist:
                    best_candidates.append((pos, sub_old, sub_new))

        if best_candidates:
            distinct_positions = {cand[0] for cand in best_candidates}
            if len(distinct_positions) > 1:
                raise PatchError(
                    f"arquivo '{display_path}', hunk #{hunk_idx} ({header}): "
                    f"correspondência ambígua com fuzz={fuzz}."
                )
            return best_candidates[0]

    raise PatchError(
        f"arquivo '{display_path}', hunk #{hunk_idx} ({header}): contexto não encontrado."
    )


def _apply_hunks_to_lines(
    initial_lines: list[str],
    initial_trailing_nl: bool,
    hunks: tuple[PatchHunk, ...],
    *,
    display_path: str,
) -> tuple[list[str], bool, int, int]:
    current = list(initial_lines)
    trailing_nl = initial_trailing_nl
    min_pos = 0
    cumulative_delta = 0
    total_added = 0
    total_removed = 0

    for hunk_idx, hunk in enumerate(hunks, start=1):
        entries = [(line[0], line[1:]) for line in hunk.lines]
        total_added += sum(1 for tag, _ in entries if tag == "+")
        total_removed += sum(1 for tag, _ in entries if tag == "-")

        if hunk.old_count == 0:
            expected_base = hunk.old_start + cumulative_delta
        else:
            expected_base = max(0, hunk.old_start - 1) + cumulative_delta

        match_pos, slice_old, slice_new = _match_hunk_slice(
            current,
            entries,
            expected_base=expected_base,
            min_pos=min_pos,
            display_path=display_path,
            hunk_idx=hunk_idx,
            header=hunk.header,
        )

        touched_eof = (match_pos + len(slice_old)) == len(current)
        current[match_pos : match_pos + len(slice_old)] = slice_new

        if not current:
            trailing_nl = False
        elif touched_eof:
            trailing_nl = not hunk.new_no_newline

        min_pos = match_pos + len(slice_new)
        cumulative_delta += len(slice_new) - len(slice_old)

    return current, trailing_nl, total_added, total_removed


def _render_bytes(lines: list[str], trailing_nl: bool, newline: str) -> bytes:
    if not lines:
        return b""
    text = newline.join(lines) + (newline if trailing_nl else "")
    return text.encode("utf-8")


def _read_utf8_file(path: pathlib.Path, display_path: str) -> tuple[bytes, str, str]:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise PatchError(f"arquivo '{display_path}': falha ao ler arquivo ({exc}).") from exc

    if b"\x00" in raw_bytes:
        raise PatchError(f"arquivo '{display_path}': arquivo binário (contém byte NUL) não suportado.")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchError(f"arquivo '{display_path}': codificação UTF-8 inválida.") from exc

    return raw_bytes, text, _detect_newline_style(text)


def _plan_patch_operations(
    file_patches: list[FilePatch],
    root: pathlib.Path,
    *,
    default_newline: str,
) -> list[PlannedFileOp]:
    planned: list[PlannedFileOp] = []

    for fp in file_patches:
        kind = fp.kind
        old_resolved = resolve_safe_patch_path(fp.old_path, root) if fp.old_path is not None else None
        new_resolved = resolve_safe_patch_path(fp.new_path, root) if fp.new_path is not None else None

        if kind == "create":
            assert new_resolved is not None
            if new_resolved.exists() or new_resolved.is_symlink():
                raise PatchError(f"arquivo '{fp.display_path}': arquivo de destino já existe.")
            if fp.hunks:
                out_lines, out_nl, added, removed = _apply_hunks_to_lines(
                    [],
                    False,
                    fp.hunks,
                    display_path=fp.display_path,
                )
                if removed != 0:
                    raise PatchError(
                        f"arquivo '{fp.display_path}': patch de criação não pode remover linhas."
                    )
                new_bytes = _render_bytes(out_lines, out_nl, default_newline)
            else:
                new_bytes = b""
                added = 0
                removed = 0
            planned.append(
                PlannedFileOp(
                    kind=kind,
                    old_path=None,
                    new_path=new_resolved,
                    display_path=fp.display_path,
                    new_bytes=new_bytes,
                    old_bytes=None,
                    added=added,
                    removed=removed,
                )
            )
            continue

        assert old_resolved is not None
        if not old_resolved.exists():
            raise PatchError(f"arquivo '{fp.display_path}': arquivo não encontrado.")
        if old_resolved.is_dir():
            raise PatchError(f"arquivo '{fp.display_path}': caminho aponta para um diretório.")

        old_bytes, text, newline = _read_utf8_file(old_resolved, fp.display_path)
        initial_lines, initial_nl = _split_content_lines(text)

        if kind == "delete":
            if fp.hunks:
                out_lines, _, added, removed = _apply_hunks_to_lines(
                    initial_lines,
                    initial_nl,
                    fp.hunks,
                    display_path=fp.display_path,
                )
                if out_lines or added != 0:
                    raise PatchError(
                        f"arquivo '{fp.display_path}': patch de remoção deve apagar todo o conteúdo."
                    )
            else:
                if old_bytes != b"":
                    raise PatchError(
                        f"arquivo '{fp.display_path}': arquivo não vazio exige hunks para remoção."
                    )
                added = 0
                removed = 0
            planned.append(
                PlannedFileOp(
                    kind=kind,
                    old_path=old_resolved,
                    new_path=None,
                    display_path=fp.display_path,
                    new_bytes=None,
                    old_bytes=old_bytes,
                    added=added,
                    removed=removed,
                )
            )
            continue

        if kind == "rename":
            assert new_resolved is not None
            same_file = False
            if new_resolved.exists() or new_resolved.is_symlink():
                try:
                    same_file = os.path.samefile(old_resolved, new_resolved)
                except OSError:
                    same_file = False
                if not same_file:
                    raise PatchError(f"arquivo '{fp.new_path}': destino do rename já existe.")

        if fp.hunks:
            out_lines, out_nl, added, removed = _apply_hunks_to_lines(
                initial_lines,
                initial_nl,
                fp.hunks,
                display_path=fp.display_path,
            )
            new_bytes = _render_bytes(out_lines, out_nl, newline)
        else:
            new_bytes = old_bytes
            added = 0
            removed = 0

        planned.append(
            PlannedFileOp(
                kind=kind,
                old_path=old_resolved,
                new_path=new_resolved,
                display_path=fp.display_path,
                new_bytes=new_bytes,
                old_bytes=old_bytes,
                added=added,
                removed=removed,
            )
        )

    return planned


def _ensure_parent_dirs(parent: pathlib.Path, created_dirs: list[pathlib.Path]) -> None:
    missing: list[pathlib.Path] = []
    cur = parent
    while not cur.exists():
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    for d in reversed(missing):
        d.mkdir()
        created_dirs.append(d)


def _write_atomic(target: pathlib.Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".apply_patch_", dir=str(target.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _commit_planned_ops(planned: list[PlannedFileOp]) -> None:
    rollback_actions: list[tuple[str, pathlib.Path, bytes | None]] = []
    created_dirs: list[pathlib.Path] = []

    try:
        for op in planned:
            try:
                if op.kind == "create":
                    assert op.new_path is not None and op.new_bytes is not None
                    _ensure_parent_dirs(op.new_path.parent, created_dirs)
                    _write_atomic(op.new_path, op.new_bytes)
                    rollback_actions.append(("unlink", op.new_path, None))
                elif op.kind == "edit":
                    assert op.new_path is not None and op.new_bytes is not None
                    _write_atomic(op.new_path, op.new_bytes)
                    rollback_actions.append(("restore", op.new_path, op.old_bytes))
                elif op.kind == "delete":
                    assert op.old_path is not None
                    op.old_path.unlink()
                    rollback_actions.append(("restore", op.old_path, op.old_bytes))
                elif op.kind == "rename":
                    assert op.old_path is not None and op.new_path is not None and op.new_bytes is not None
                    _ensure_parent_dirs(op.new_path.parent, created_dirs)
                    same_file = False
                    if op.new_path.exists():
                        try:
                            same_file = os.path.samefile(op.old_path, op.new_path)
                        except OSError:
                            same_file = False
                    if same_file:
                        op.old_path.unlink()
                        rollback_actions.append(("restore", op.old_path, op.old_bytes))
                        _write_atomic(op.new_path, op.new_bytes)
                        rollback_actions.append(("unlink", op.new_path, None))
                    else:
                        _write_atomic(op.new_path, op.new_bytes)
                        rollback_actions.append(("unlink", op.new_path, None))
                        op.old_path.unlink()
                        rollback_actions.append(("restore", op.old_path, op.old_bytes))
            except OSError as exc:
                raise PatchError(
                    f"falha ao aplicar patch em '{op.display_path}' (alterações revertidas): {exc}"
                ) from exc
    except Exception:
        for action, path, data in reversed(rollback_actions):
            try:
                if action == "unlink":
                    if path.exists():
                        path.unlink()
                elif action == "restore" and data is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
            except OSError:
                pass
        for created_dir in reversed(created_dirs):
            try:
                created_dir.rmdir()
            except OSError:
                pass
        raise


def tool_apply_patch(
    patch: str,
    *,
    root_dir: str | pathlib.Path | None = None,
) -> str:
    """Valida e aplica atomicamente um diff unificado multi-arquivo dentro do workspace."""
    effective_root = (
        pathlib.Path(root_dir).resolve() if root_dir is not None else pathlib.Path.cwd().resolve()
    )
    has_crlf_only = (
        isinstance(patch, str)
        and "\r\n" in patch
        and "\n" not in patch.replace("\r\n", "")
    )
    default_newline = "\r\n" if has_crlf_only else "\n"

    try:
        file_patches = parse_unified_diff(patch)
        planned = _plan_patch_operations(
            file_patches,
            effective_root,
            default_newline=default_newline,
        )
        _commit_planned_ops(planned)
    except PatchError as exc:
        return f"ERRO: {exc}"

    total_added = sum(op.added for op in planned)
    total_removed = sum(op.removed for op in planned)
    noun = "arquivo" if len(planned) == 1 else "arquivos"
    lines = [f"Patch aplicado em {len(planned)} {noun} (+{total_added}/-{total_removed}):"]
    for op in planned:
        if op.kind == "rename" and op.old_path is not None and op.new_path is not None:
            rel_old = op.old_path.relative_to(effective_root).as_posix()
            rel_new = op.new_path.relative_to(effective_root).as_posix()
            lines.append(f"- rename {rel_old} -> {rel_new} (+{op.added}/-{op.removed})")
        else:
            lines.append(f"- {op.kind} {op.display_path} (+{op.added}/-{op.removed})")
    return "\n".join(lines)


APPLY_PATCH_SPEC = ToolSpec(
    name="apply_patch",
    description=(
        "Aplica atomicamente um diff unificado (---/+++/@@) para criar, editar, "
        "renomear ou remover múltiplos arquivos no workspace."
    ),
    parameters={
        "type": "object",
        "properties": {
            "patch": {
                "type": "string",
                "description": (
                    "Diff unificado completo (suporta ---/+++/@@ e cabeçalhos diff --git). "
                    "Se qualquer hunk falhar, nenhum arquivo é alterado."
                ),
            },
        },
        "required": ["patch"],
    },
    handler=tool_apply_patch,
    checks_path=True,
    requires_approval=True,
)
