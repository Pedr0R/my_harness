import { describe, expect, it } from "vitest";
import {
  escapeHtml,
  highlightCodeTokens,
  renderMarkdownHtml,
  sanitizeUrl,
} from "../services/markdownRenderer";

describe("escapeHtml & sanitizeUrl", () => {
  it("escapes all HTML metacharacters", () => {
    expect(escapeHtml(`<script>alert("x" & 'y')</script>`)).toBe(
      "&lt;script&gt;alert(&quot;x&quot; &amp; &#39;y&#39;)&lt;/script&gt;",
    );
  });

  it("permits only http, https, and mailto URLs", () => {
    expect(sanitizeUrl("https://example.com/docs?a=1&b=2")).toBe("https://example.com/docs?a=1&b=2");
    expect(sanitizeUrl("http://127.0.0.1:8000/api")).toBe("http://127.0.0.1:8000/api");
    expect(sanitizeUrl("mailto:dev@example.com")).toBe("mailto:dev@example.com");

    expect(sanitizeUrl("javascript:alert(1)")).toBeNull();
    expect(sanitizeUrl("JAVASCRIPT:alert(1)")).toBeNull();
    expect(sanitizeUrl("data:text/html,<script>alert(1)</script>")).toBeNull();
    expect(sanitizeUrl("vbscript:msgbox(1)")).toBeNull();
    expect(sanitizeUrl("/relative/path")).toBeNull();
    expect(sanitizeUrl("")).toBeNull();
  });
});

describe("highlightCodeTokens", () => {
  it("highlights keywords, strings, comments, and numbers while escaping HTML", () => {
    const code = `const count = 42; // <tag>\nconst msg = "hi";`;
    const html = highlightCodeTokens(code);

    expect(html).toContain(`<span class="tok-kw">const</span>`);
    expect(html).toContain(`<span class="tok-num">42</span>`);
    expect(html).toContain(`<span class="tok-cmt">// &lt;tag&gt;</span>`);
    expect(html).toContain(`<span class="tok-str">&quot;hi&quot;</span>`);
    expect(html).not.toContain("<tag>");
  });
});

describe("renderMarkdownHtml", () => {
  it("renders headings, formatting, lists, blockquotes, tables, and fenced code blocks", () => {
    const md = [
      "# Título Principal",
      "",
      "Texto com **negrito**, *itálico*, ~~riscado~~ e `const x = 1`.",
      "",
      "> Linha citada",
      "",
      "- Item A",
      "- Item B",
      "",
      "1. Primeiro",
      "2. Segundo",
      "",
      "| Coluna | Valor |",
      "| --- | --- |",
      "| A | 1 |",
      "",
      "```ts",
      "const ok = true;",
      "```",
    ].join("\n");

    const html = renderMarkdownHtml(md);

    expect(html).toContain("<h1>Título Principal</h1>");
    expect(html).toContain("<strong>negrito</strong>");
    expect(html).toContain("<em>itálico</em>");
    expect(html).toContain("<del>riscado</del>");
    expect(html).toContain(`<code class="inline-code">const x = 1</code>`);
    expect(html).toContain("<blockquote>Linha citada</blockquote>");
    expect(html).toContain("<ul><li>Item A</li><li>Item B</li></ul>");
    expect(html).toContain("<ol><li>Primeiro</li><li>Segundo</li></ol>");
    expect(html).toContain(`<div class="md-table-wrap"><table><thead><tr><th>Coluna</th><th>Valor</th></tr></thead><tbody><tr><td>A</td><td>1</td></tr></tbody></table></div>`);
    expect(html).toContain(`class="code-copy-btn"`);
    expect(html).toContain(`data-copy-raw="${encodeURIComponent("const ok = true;")}"`);
    expect(html).toContain(`<span class="tok-kw">const</span>`);
  });

  it("prevents XSS in raw HTML tags, unsafe links, and code blocks", () => {
    const md = [
      `<img src=x onerror="alert(1)">`,
      `[clique](javascript:alert(1))`,
      `[seguro](https://example.com?a=1&b=2)`,
    ].join("\n\n");

    const html = renderMarkdownHtml(md);

    expect(html).not.toContain("<img");
    expect(html).toContain("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;");
    expect(html).not.toContain(`href="javascript:`);
    expect(html).toContain("clique (javascript:alert(1))");
    expect(html).toContain(
      `<a href="https://example.com?a=1&amp;b=2" target="_blank" rel="noopener noreferrer">seguro</a>`,
    );
  });
});
