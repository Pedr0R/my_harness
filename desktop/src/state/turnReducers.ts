import {
  DEFAULT_AGENT_NAME,
  type ApprovalAction,
  type ExecutionPipelineState,
  type HarnessState,
  type LiveAssistantTurn,
  type LiveTurnSegment,
  type SseEvent,
  type ToolCallRecord,
  type UndoResult,
} from "../models/harnessTypes";
import { formatCostUsd } from "../services/diffFormatter";

function resolveTurnAgentName(current: string, incoming: string): string {
  return incoming && incoming !== DEFAULT_AGENT_NAME ? incoming : current;
}

export function deriveExecutionPipeline(
  harnessState: HarnessState | null,
  liveTurn: LiveAssistantTurn | null,
  isStreaming: boolean,
): ExecutionPipelineState {
  if (isStreaming || liveTurn !== null) {
    const segments = liveTurn?.segments ?? [];
    const runningSeg = segments.find((seg) => seg.kind === "tool" && seg.tool.status === "running");
    const runningToolName = runningSeg?.kind === "tool" ? runningSeg.tool.toolName : null;
    const pendingApproval = harnessState?.pendingApproval ?? null;
    if (runningToolName !== null || pendingApproval !== null) {
      return { activeStage: "tool", activeToolName: runningToolName ?? pendingApproval?.toolName ?? null };
    }
    const hasCompletedTool = segments.some(
      (seg) => seg.kind === "tool" && (seg.tool.status === "done" || seg.tool.status === "failed"),
    );
    return hasCompletedTool
      ? { activeStage: "verification", activeToolName: null }
      : { activeStage: "thought", activeToolName: null };
  }
  return (harnessState?.session.history.length ?? 0) > 0
    ? { activeStage: "completed", activeToolName: null }
    : { activeStage: "prompt", activeToolName: null };
}

function appendTokenSegment(
  segments: readonly LiveTurnSegment[],
  text: string,
  nextId: () => string,
): readonly LiveTurnSegment[] {
  const last = segments[segments.length - 1];
  return last && last.kind === "markdown"
    ? [...segments.slice(0, -1), { ...last, text: last.text + text }]
    : [...segments, { kind: "markdown", id: nextId(), text }];
}

function completeToolSegment(
  segments: readonly LiveTurnSegment[],
  event: Extract<SseEvent, { readonly kind: "tool_end" }>,
  nextId: () => string,
): readonly LiveTurnSegment[] {
  const byId = event.toolCallId
    ? segments.findIndex((s) => s.kind === "tool" && s.tool.toolCallId === event.toolCallId)
    : -1;
  const idx =
    byId >= 0
      ? byId
      : segments.findIndex(
          (s) => s.kind === "tool" && s.tool.status === "running" && s.tool.toolName === event.toolName,
        );
  const status: ToolCallRecord["status"] = event.failed ? "failed" : "done";

  if (idx >= 0) {
    const existing = segments[idx];
    if (existing && existing.kind === "tool") {
      const updatedTool: ToolCallRecord = {
        ...existing.tool,
        status,
        toolOutput: event.toolOutput,
        durationMs: event.durationMs,
      };
      return [...segments.slice(0, idx), { ...existing, tool: updatedTool }, ...segments.slice(idx + 1)];
    }
  }

  const fallbackTool: ToolCallRecord = {
    toolCallId: event.toolCallId || nextId(),
    toolName: event.toolName,
    toolArgs: {},
    previewKind: "json",
    previewText: "",
    agentName: event.agentName,
    status,
    toolOutput: event.toolOutput,
    durationMs: event.durationMs,
  };
  return [...segments, { kind: "tool", id: nextId(), tool: fallbackTool }];
}

function formatDoneFooter(state: HarnessState): string {
  const parts = [`${state.metrics.nTurns} turnos`, formatCostUsd(state.metrics.cost)];
  if (state.checkpoint.availableUndos > 0) parts.push("checkpoint pronto (/undo)");
  return parts.join(" · ");
}

export function formatUndoDetail(result: UndoResult): string {
  const details = [
    result.message,
    result.restoredFiles > 0 ? `Restaurados: ${result.restoredFiles}` : "",
    result.removedFiles > 0 ? `Removidos: ${result.removedFiles}` : "",
  ].filter(Boolean);
  return details.join(" · ") || (result.ok ? "Workspace restaurado." : "Nenhuma alteração revertida.");
}

export function applyResolvedApprovalState(
  prev: HarnessState | null,
  action: ApprovalAction,
  approvalId?: string,
): HarnessState | null {
  if (!prev) return prev;
  const clearPending = !approvalId || prev.pendingApproval?.approvalId === approvalId;
  return {
    ...prev,
    phase: "streaming",
    pendingApproval: clearPending ? null : prev.pendingApproval,
    permissions: action === "approve_all" ? { ...prev.permissions, autoApprove: true } : prev.permissions,
  };
}

export function applyStreamEventToTurn(
  turn: LiveAssistantTurn,
  event: SseEvent,
  nextId: () => string,
): LiveAssistantTurn {
  switch (event.kind) {
    case "status": {
      const last = turn.segments[turn.segments.length - 1];
      return last && last.kind === "markdown" ? turn : { ...turn, thinkingLabel: event.message || "Processando…" };
    }
    case "token":
      return event.text
        ? {
            ...turn,
            agentName: resolveTurnAgentName(turn.agentName, event.agentName),
            thinkingLabel: null,
            segments: appendTokenSegment(turn.segments, event.text, nextId),
          }
        : turn;
    case "tool_start": {
      const tool: ToolCallRecord = {
        toolCallId: event.toolCallId,
        toolName: event.toolName,
        toolArgs: event.toolArgs,
        previewKind: event.previewKind,
        previewText: event.previewText,
        agentName: event.agentName,
        status: "running",
        toolOutput: null,
        durationMs: null,
      };
      return {
        ...turn,
        agentName: resolveTurnAgentName(turn.agentName, event.agentName),
        thinkingLabel: `Executando ${event.toolName}…`,
        segments: [...turn.segments, { kind: "tool", id: nextId(), tool }],
      };
    }
    case "approval_required":
      return { ...turn, thinkingLabel: "Aguardando confirmação humana…" };
    case "approval_resolved":
      return {
        ...turn,
        thinkingLabel: event.action === "reject" ? "Ajustando plano após recusa…" : "Executando ferramenta aprovada…",
      };
    case "tool_end":
      return {
        ...turn,
        agentName: resolveTurnAgentName(turn.agentName, event.agentName),
        thinkingLabel: "Analisando resultado…",
        segments: completeToolSegment(turn.segments, event, nextId),
      };
    case "final": {
      const hasMarkdown = turn.segments.some((seg) => seg.kind === "markdown");
      const finalSegment: LiveTurnSegment | null =
        !hasMarkdown && event.text ? { kind: "markdown", id: nextId(), text: event.text } : null;
      return {
        ...turn,
        agentName: resolveTurnAgentName(turn.agentName, event.agentName),
        thinkingLabel: null,
        segments: finalSegment ? [...turn.segments, finalSegment] : turn.segments,
      };
    }
    case "error": {
      const message = event.rollbackMessage ? `${event.message} (${event.rollbackMessage})` : event.message;
      return { ...turn, thinkingLabel: null, segments: [...turn.segments, { kind: "error", id: nextId(), message }] };
    }
    case "done":
      return { ...turn, thinkingLabel: null, footer: formatDoneFooter(event.state) };
    default: {
      const _exhaustive: never = event;
      return _exhaustive;
    }
  }
}
