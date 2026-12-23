export interface DiffLine {
  readonly kind: "add" | "del" | "hunk" | "meta" | "ctx";
  readonly text: string;
}

const PRIORITY_ARG_KEYS: readonly string[] = ["path", "pattern", "query", "task"];

function classifySingleDiffLine(line: string): DiffLine {
  if (line.startsWith("@@")) {
    return { kind: "hunk", text: line };
  }
  if (line.startsWith("+++") || line.startsWith("---")) {
    return { kind: "meta", text: line };
  }
  if (line.startsWith("+")) {
    return { kind: "add", text: line };
  }
  if (line.startsWith("-")) {
    return { kind: "del", text: line };
  }
  return { kind: "ctx", text: line };
}

export function classifyDiffLines(diffText: string): readonly DiffLine[] {
  if (diffText.length === 0) {
    return [];
  }
  return diffText
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map(classifySingleDiffLine);
}

function collapseWhitespace(value: string): string {
  return value.replace(/\s+/g, " ").trim();
}

function formatArgValue(value: unknown): string {
  if (typeof value === "string") {
    return value;
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export function summarizeToolArgs(
  toolName: string,
  toolArgs: Readonly<Record<string, unknown>>,
): string {
  if (toolName === "bash" && typeof toolArgs.cmd === "string" && toolArgs.cmd.trim().length > 0) {
    return collapseWhitespace(toolArgs.cmd);
  }

  for (const key of PRIORITY_ARG_KEYS) {
    const candidate = toolArgs[key];
    if (typeof candidate === "string" && candidate.trim().length > 0) {
      return collapseWhitespace(candidate);
    }
  }

  if (toolName === "apply_patch" && typeof toolArgs.patch === "string") {
    const match = toolArgs.patch.match(/^\+\+\+\s+(?:b\/)?(.+)$/m);
    if (match?.[1]) {
      return collapseWhitespace(match[1]);
    }
    return `${toolArgs.patch.length} chars`;
  }

  const entries = Object.entries(toolArgs);
  if (entries.length === 0) {
    return "";
  }
  return collapseWhitespace(entries.map(([key, value]) => `${key}=${formatArgValue(value)}`).join(", "));
}

export function formatCostUsd(value: number): string {
  if (!Number.isFinite(value)) {
    return "$0.0000";
  }
  return `$${value.toFixed(4)}`;
}

export function formatCostLimitUsd(value: number): string {
  if (!Number.isFinite(value)) {
    return "$0.00";
  }
  return value >= 1 ? `$${value.toFixed(2)}` : `$${value.toFixed(4)}`;
}

export function formatDurationMs(durationMs: number | null): string | null {
  if (durationMs === null || !Number.isFinite(durationMs) || durationMs < 0) {
    return null;
  }
  if (durationMs < 100) {
    return `${Math.round(durationMs)}ms`;
  }
  return `${(durationMs / 1000).toFixed(1)}s`;
}
