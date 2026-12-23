const CODE_KEYWORDS: ReadonlySet<string> = new Set([
  "async",
  "await",
  "break",
  "case",
  "catch",
  "class",
  "const",
  "continue",
  "def",
  "default",
  "del",
  "elif",
  "else",
  "enum",
  "export",
  "extends",
  "false",
  "False",
  "finally",
  "for",
  "from",
  "function",
  "if",
  "import",
  "in",
  "interface",
  "is",
  "lambda",
  "let",
  "match",
  "new",
  "nil",
  "none",
  "None",
  "not",
  "null",
  "or",
  "pass",
  "public",
  "private",
  "raise",
  "return",
  "self",
  "static",
  "struct",
  "super",
  "switch",
  "this",
  "throw",
  "true",
  "True",
  "try",
  "type",
  "typeof",
  "undefined",
  "var",
  "void",
  "while",
  "with",
  "yield",
]);

const ALLOWED_PROTOCOLS: ReadonlySet<string> = new Set(["http:", "https:", "mailto:"]);

const TOKEN_PATTERN =
  /(#.*$|\/\/.*$|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/gm;

const FENCED_BLOCK_PATTERN = /```([A-Za-z0-9_+-]*)\n?([\s\S]*?)```/g;
const CODE_BLOCK_PLACEHOLDER_PATTERN = /^\u0000CB(\d+)\u0000$/;
const TABLE_SEPARATOR_PATTERN = /^\s*\|?[\s:-]+\|[\s|:-]*$/;

export function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function sanitizeUrl(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed || /[\u0000-\u001F\u007F\s]/.test(trimmed)) {
    return null;
  }
  try {
    const parsed = new URL(trimmed);
    return ALLOWED_PROTOCOLS.has(parsed.protocol.toLowerCase()) ? trimmed : null;
  } catch {
    return null;
  }
}

function classifyCodeToken(token: string): string {
  if (token.startsWith("#") || token.startsWith("//") || token.startsWith("/*")) {
    return "tok-cmt";
  }
  if (token.startsWith('"') || token.startsWith("'") || token.startsWith("`")) {
    return "tok-str";
  }
  if (/^\d/.test(token)) {
    return "tok-num";
  }
  if (CODE_KEYWORDS.has(token)) {
    return "tok-kw";
  }
  return "";
}

export function highlightCodeTokens(rawCode: string): string {
  const tokenRe = new RegExp(TOKEN_PATTERN.source, TOKEN_PATTERN.flags);
  let output = "";
  let lastIndex = 0;

  let match = tokenRe.exec(rawCode);
  while (match !== null) {
    if (match.index > lastIndex) {
      output += escapeHtml(rawCode.slice(lastIndex, match.index));
    }
    const token = match[0];
    const tokenClass = classifyCodeToken(token);
    const escaped = escapeHtml(token);
    output += tokenClass ? `<span class="${tokenClass}">${escaped}</span>` : escaped;
    lastIndex = tokenRe.lastIndex;
    match = tokenRe.exec(rawCode);
  }

  if (lastIndex < rawCode.length) {
    output += escapeHtml(rawCode.slice(lastIndex));
  }
  return output;
}

function applyInlineFormatting(escapedText: string): string {
  let formatted = escapedText.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  formatted = formatted.replace(/~~([^~]+)~~/g, "<del>$1</del>");
  formatted = formatted.replace(/(^|[\s(])\*([^*\n]+)\*(?=$|[\s).,!?:;])/g, "$1<em>$2</em>");
  return formatted;
}

function renderInlineMarkdown(rawText: string): string {
  const placeholders: string[] = [];
  const stash = (html: string): string => {
    const idx = placeholders.push(html) - 1;
    return `\u0000IN${idx}\u0000`;
  };

  let work = rawText.replace(/`([^`\n]+)`/g, (_, code: string) =>
    stash(`<code class="inline-code">${escapeHtml(code)}</code>`),
  );

  work = work.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label: string, url: string) => {
    const safeUrl = sanitizeUrl(url);
    const safeLabel = applyInlineFormatting(escapeHtml(label));
    if (!safeUrl) {
      return stash(`${safeLabel} (${escapeHtml(url)})`);
    }
    return stash(`<a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer">${safeLabel}</a>`);
  });

  work = applyInlineFormatting(escapeHtml(work));
  return work.replace(/\u0000IN(\d+)\u0000/g, (_, idx: string) => placeholders[Number(idx)] ?? "");
}

function renderCodeBlockHtml(lang: string, rawCode: string): string {
  const cleanCode = rawCode.endsWith("\n") ? rawCode.slice(0, -1) : rawCode;
  const langLabel = lang ? escapeHtml(lang) : "text";
  const encodedRaw = encodeURIComponent(cleanCode);
  return (
    `<div class="code-block">` +
    `<div class="code-block-header">` +
    `<span>${langLabel}</span>` +
    `<button type="button" class="code-copy-btn" data-copy-raw="${encodedRaw}">Copiar</button>` +
    `</div>` +
    `<pre><code>${highlightCodeTokens(cleanCode)}</code></pre>` +
    `</div>`
  );
}

function parseTableRow(row: string): readonly string[] {
  return row
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isBlockStart(line: string): boolean {
  const trimmed = line.trim();
  return (
    trimmed.length === 0 ||
    CODE_BLOCK_PLACEHOLDER_PATTERN.test(trimmed) ||
    /^(#{1,6})\s+/.test(line) ||
    /^>\s?/.test(trimmed) ||
    /^[-*]\s+/.test(trimmed) ||
    /^\d+\.\s+/.test(trimmed) ||
    /^(?:---|\*\*\*|___)\s*$/.test(trimmed)
  );
}

function renderTableBlock(lines: readonly string[], startIndex: number): { readonly html: string; readonly nextIndex: number } {
  const headerLine = lines[startIndex] ?? "";
  const headers = parseTableRow(headerLine);
  let index = startIndex + 2;
  const rows: (readonly string[])[] = [];

  while (index < lines.length) {
    const current = lines[index] ?? "";
    if (!current.trim().includes("|")) {
      break;
    }
    rows.push(parseTableRow(current));
    index += 1;
  }

  const thead = `<thead><tr>${headers.map((h) => `<th>${renderInlineMarkdown(h)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map((row) => `<tr>${row.map((cell) => `<td>${renderInlineMarkdown(cell)}</td>`).join("")}</tr>`)
    .join("")}</tbody>`;
  return {
    html: `<div class="md-table-wrap"><table>${thead}${tbody}</table></div>`,
    nextIndex: index,
  };
}

function collectMatchingLines(
  lines: readonly string[],
  startIndex: number,
  pattern: RegExp,
  stripPrefix: RegExp,
): { readonly items: readonly string[]; readonly nextIndex: number } {
  const items: string[] = [];
  let index = startIndex;
  while (index < lines.length) {
    const trimmed = (lines[index] ?? "").trim();
    if (!pattern.test(trimmed)) {
      break;
    }
    items.push(trimmed.replace(stripPrefix, ""));
    index += 1;
  }
  return { items, nextIndex: index };
}

export function renderMarkdownHtml(rawMarkdown: string): string {
  const normalized = rawMarkdown.replace(/\r\n?/g, "\n");
  const codeBlocks: string[] = [];

  const withPlaceholders = normalized.replace(FENCED_BLOCK_PATTERN, (_, lang: string, code: string) => {
    const idx = codeBlocks.push(renderCodeBlockHtml(lang, code)) - 1;
    return `\n\u0000CB${idx}\u0000\n`;
  });

  const lines = withPlaceholders.split("\n");
  const chunks: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i] ?? "";
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    const cbMatch = trimmed.match(CODE_BLOCK_PLACEHOLDER_PATTERN);
    if (cbMatch?.[1] !== undefined) {
      chunks.push(codeBlocks[Number(cbMatch[1])] ?? "");
      i += 1;
      continue;
    }

    if (/^(?:---|\*\*\*|___)\s*$/.test(trimmed)) {
      chunks.push("<hr>");
      i += 1;
      continue;
    }

    const headingMatch = line.match(/^(#{1,6})\s+(.+)$/);
    if (headingMatch?.[1] && headingMatch[2]) {
      const level = headingMatch[1].length;
      chunks.push(`<h${level}>${renderInlineMarkdown(headingMatch[2].trim())}</h${level}>`);
      i += 1;
      continue;
    }

    if (/^>\s?/.test(trimmed)) {
      const { items, nextIndex } = collectMatchingLines(lines, i, /^>\s?/, /^>\s?/);
      chunks.push(`<blockquote>${items.map(renderInlineMarkdown).join("<br>")}</blockquote>`);
      i = nextIndex;
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const { items, nextIndex } = collectMatchingLines(lines, i, /^[-*]\s+/, /^[-*]\s+/);
      chunks.push(`<ul>${items.map((item) => `<li>${renderInlineMarkdown(item)}</li>`).join("")}</ul>`);
      i = nextIndex;
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const { items, nextIndex } = collectMatchingLines(lines, i, /^\d+\.\s+/, /^\d+\.\s+/);
      chunks.push(`<ol>${items.map((item) => `<li>${renderInlineMarkdown(item)}</li>`).join("")}</ol>`);
      i = nextIndex;
      continue;
    }

    const nextLine = lines[i + 1];
    if (trimmed.includes("|") && nextLine !== undefined && TABLE_SEPARATOR_PATTERN.test(nextLine)) {
      const table = renderTableBlock(lines, i);
      chunks.push(table.html);
      i = table.nextIndex;
      continue;
    }

    const paraLines: string[] = [];
    while (i < lines.length && !isBlockStart(lines[i] ?? "")) {
      const candidate = lines[i] ?? "";
      const following = lines[i + 1];
      if (
        paraLines.length > 0 &&
        candidate.includes("|") &&
        following !== undefined &&
        TABLE_SEPARATOR_PATTERN.test(following)
      ) {
        break;
      }
      paraLines.push(candidate);
      i += 1;
    }
    chunks.push(`<p>${paraLines.map(renderInlineMarkdown).join("<br>")}</p>`);
  }

  return chunks.join("");
}
