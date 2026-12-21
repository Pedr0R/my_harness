import { useState } from "react";
import type { ReactElement } from "react";
import { DEFAULT_AGENT_NAME, type ToolCallRecord } from "../models/harnessTypes";
import { classifyDiffLines, formatDurationMs, summarizeToolArgs } from "../services/diffFormatter";
import { IconBolt, IconCheck, IconChevronRight, IconClose, IconWrench } from "./Icons";

export interface ToolCallCardProps {
  readonly tool: ToolCallRecord;
}

function renderStatusBadge(tool: ToolCallRecord): ReactElement {
  const formattedDuration = formatDurationMs(tool.durationMs);
  const durationSuffix = formattedDuration !== null ? ` (${formattedDuration})` : "";
  switch (tool.status) {
    case "running":
      return (
        <span className="tool-status-pill is-running">
          <IconChevronRight size={11} />
          <span>EXECUTANDO</span>
        </span>
      );
    case "done":
      return (
        <span className="tool-status-pill is-done">
          <IconCheck size={11} />
          <span>{`SUCESSO${durationSuffix}`}</span>
        </span>
      );
    case "failed":
      return (
        <span className="tool-status-pill is-failed">
          <IconClose size={11} />
          <span>{`ERRO${durationSuffix}`}</span>
        </span>
      );
    default: {
      const _exhaustive: never = tool.status;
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
  if (tool.previewText.trim().length > 0) return tool.previewText;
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
        <div className="diff-view">
          {diffLines.map((line, idx) => (
            <div key={idx} className={`diff-line diff-${line.kind}`}>
              {line.text || " "}
            </div>
          ))}
        </div>
      );
    }

    case "command": {
      const cmd = tool.previewText || (typeof tool.toolArgs.cmd === "string" ? tool.toolArgs.cmd : "");
      return <pre className="tool-code-pre">{`$ ${cmd}`}</pre>;
    }

    case "json": {
      const display =
        tool.previewText.trim().length > 0
          ? tool.previewText
          : JSON.stringify(tool.toolArgs, null, 2);
      return <pre className="tool-code-pre">{display}</pre>;
    }

    default: {
      const _exhaustive: never = tool.previewKind;
      return _exhaustive;
    }
  }
}

export function ToolCallCard({ tool }: ToolCallCardProps): ReactElement {
  const [isOpen, setIsOpen] = useState<boolean>(
    () => tool.status === "running" || tool.previewKind === "diff",
  );

  const showSubagent = Boolean(tool.agentName && tool.agentName !== DEFAULT_AGENT_NAME);
  const summaryText = summarizeToolArgs(tool.toolName, tool.toolArgs);

  const outputText = tool.toolOutput;
  const outputLines = outputText ? outputText.split(/\r?\n/).length : 0;
  const outputLabel = outputText
    ? `Saída (${outputLines} ${outputLines === 1 ? "linha" : "linhas"})`
    : "Saída (vazia)";

  return (
    <details
      className={`tool-card tool-card--${tool.status}`}
      open={isOpen}
      onToggle={(event) => setIsOpen(event.currentTarget.open)}
    >
      <summary className="tool-summary" aria-expanded={isOpen}>
        <span className="tool-summary-left">
          <span className="tool-lead-icon" aria-hidden="true">
            {tool.status === "running" ? <IconBolt size={13} /> : <IconWrench size={13} />}
          </span>
          <span className="tool-kicker">FERRAMENTA</span>
          <span className="tool-name">{tool.toolName || "tool"}</span>
          {showSubagent ? <span className="subagent-badge">{tool.agentName}</span> : null}
          {summaryText ? (
            <span className="tool-arg-preview" title={summaryText}>
              {summaryText}
            </span>
          ) : null}
        </span>

        <span className="tool-summary-right">
          {renderStatusBadge(tool)}
          <span className="tool-chevron" aria-hidden="true">
            <IconChevronRight size={12} />
          </span>
        </span>
      </summary>

      <div className="tool-body">
        {renderPreviewBody(tool)}

        {outputText !== null ? (
          <details className="tool-output-details" open={tool.status === "failed"}>
            <summary>
              {tool.status === "failed" ? <IconClose size={12} /> : <IconCheck size={12} />}
              <span>{outputLabel}</span>
            </summary>
            <pre className="tool-output-pre">{outputText || "(sem saída)"}</pre>
          </details>
        ) : null}
      </div>
    </details>
  );
}
