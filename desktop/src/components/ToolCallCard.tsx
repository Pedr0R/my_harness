import type { ReactElement } from "react";
import { DEFAULT_AGENT_NAME, type ToolCallRecord } from "../models/harnessTypes";
import { classifyDiffLines, summarizeToolArgs } from "../services/diffFormatter";

export interface ToolCallCardProps {
  readonly tool: ToolCallRecord;
}

function statusGlyphInfo(status: ToolCallRecord["status"]): {
  readonly glyph: string;
  readonly className: string;
} {
  switch (status) {
    case "running":
      return { glyph: "▸", className: "tool-glyph is-running" };
    case "done":
      return { glyph: "✓", className: "tool-glyph is-done" };
    case "failed":
      return { glyph: "✕", className: "tool-glyph is-failed" };
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

function synthesizeSearchReplaceDiff(args: Readonly<Record<string, unknown>>): string {
  const pathVal = typeof args.path === "string" && args.path ? args.path : null;
  const header = pathVal
    ? `--- ${pathVal}\n+++ ${pathVal}\n@@ search_replace @@\n`
    : "@@ search_replace @@\n";
  const oldVal = String(args.old_string ?? args.search ?? "");
  const newVal = String(args.new_string ?? args.replace ?? "");
  const delLines = oldVal.replace(/\r\n?/g, "\n").split("\n").map((line) => `- ${line}`);
  const addLines = newVal.replace(/\r\n?/g, "\n").split("\n").map((line) => `+ ${line}`);
  return `${header}${delLines.join("\n")}\n${addLines.join("\n")}`;
}

function resolveDiffSource(tool: ToolCallRecord): string {
  if (tool.previewText.trim().length > 0) {
    return tool.previewText;
  }
  if (tool.toolName === "apply_patch" && typeof tool.toolArgs.patch === "string") {
    return tool.toolArgs.patch;
  }
  return synthesizeSearchReplaceDiff(tool.toolArgs);
}

function renderPreviewBody(tool: ToolCallRecord): ReactElement {
  switch (tool.previewKind) {
    case "diff": {
      const diffLines = classifyDiffLines(resolveDiffSource(tool));
      return (
        <div>
          <div className="tool-section-label">Diff</div>
          <div className="diff-view">
            {diffLines.map((line, idx) => (
              <div key={idx} className={`diff-line diff-${line.kind}`}>
                {line.text || " "}
              </div>
            ))}
          </div>
        </div>
      );
    }

    case "command": {
      const cmd = tool.previewText || (typeof tool.toolArgs.cmd === "string" ? tool.toolArgs.cmd : "");
      return (
        <div>
          <div className="tool-section-label">Comando</div>
          <pre className="tool-code-pre">{`$ ${cmd}`}</pre>
        </div>
      );
    }

    case "json": {
      const display =
        tool.previewText.trim().length > 0
          ? tool.previewText
          : JSON.stringify(tool.toolArgs, null, 2);
      return (
        <div>
          <div className="tool-section-label">Argumentos</div>
          <pre className="tool-code-pre">{display}</pre>
        </div>
      );
    }

    default: {
      const _exhaustive: never = tool.previewKind;
      return _exhaustive;
    }
  }
}

export function ToolCallCard({ tool }: ToolCallCardProps): ReactElement {
  const { glyph, className: glyphClass } = statusGlyphInfo(tool.status);
  const showSubagent = Boolean(tool.agentName && tool.agentName !== DEFAULT_AGENT_NAME);
  const summaryText = summarizeToolArgs(tool.toolName, tool.toolArgs);

  const outputText = tool.toolOutput;
  const outputLines = outputText ? outputText.split(/\r?\n/).length : 0;
  const outputLabel = outputText
    ? `Saída (${outputLines} ${outputLines === 1 ? "linha" : "linhas"})`
    : "Saída (vazia)";

  return (
    <details className="tool-card">
      <summary className="tool-summary">
        <span className={glyphClass}>{glyph}</span>
        <span className="tool-name">{tool.toolName || "tool"}</span>
        {showSubagent ? <span className="subagent-badge">{tool.agentName}</span> : null}
        <span className="tool-arg-preview" title={summaryText}>{summaryText}</span>
        <span className="tool-chevron" aria-hidden="true">▸</span>
      </summary>

      <div className="tool-body">
        {renderPreviewBody(tool)}

        {outputText !== null ? (
          <details className="tool-output-details" open={tool.status === "failed"}>
            <summary>{outputLabel}</summary>
            <pre className="tool-output-pre">{outputText || "(sem saída)"}</pre>
          </details>
        ) : null}
      </div>
    </details>
  );
}
