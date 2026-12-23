import {
  DEFAULT_AGENT_NAME,
  type ActiveSessionSnapshot,
  type ApprovalAction,
  type CheckpointSummary,
  type GuardrailKey,
  type GuardrailsSummary,
  type HarnessState,
  type HistoryEntry,
  type PendingApproval,
  type PermissionsSummary,
  type PreviewKind,
  type ProviderSummary,
  type RunPhase,
  type SavedSessionMeta,
  type SessionMetrics,
  type SseEvent,
  type ThemeUpdateResult,
  type ToolCallRecord,
  type UndoResult,
  type WebTheme,
  type WorkspaceTreeNode,
  type WorkspaceTreeSnapshot,
} from "./harnessTypes";

const FAILED_OUTPUT_PREFIXES: readonly string[] = ["erro", "error", "[erro", "blocked", "ação recusada"];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isWebTheme(value: unknown): value is WebTheme {
  return value === "dark" || value === "light" || value === "colorblind";
}

function isRunPhase(value: unknown): value is RunPhase {
  return value === "idle" || value === "streaming" || value === "awaiting_approval";
}

function isApprovalAction(value: unknown): value is ApprovalAction {
  return value === "approve" || value === "reject" || value === "approve_all";
}

function isPreviewKind(value: unknown): value is PreviewKind {
  return value === "command" || value === "diff" || value === "json";
}

function isCheckpointStatus(value: unknown): value is CheckpointSummary["status"] {
  return value === "ativo" || value === "indisponível" || value === "desabilitado";
}

function isToolStatus(value: unknown): value is ToolCallRecord["status"] {
  return value === "running" || value === "done" || value === "failed";
}

function isWorkspaceNodeKind(value: unknown): value is WorkspaceTreeNode["kind"] {
  return value === "dir" || value === "file";
}

function expectRecord(value: unknown, label: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw new Error(`Invalid ${label}: expected object.`);
  }
  return value;
}

function readString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function readNonEmptyString(value: unknown, fallback: string): string {
  return typeof value === "string" && value.trim().length > 0 ? value : fallback;
}

function readNullableString(value: unknown): string | null {
  if (typeof value !== "string") {
    return null;
  }
  return value.length > 0 ? value : null;
}

function readNumber(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function readNullableNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function readCountField(value: unknown): number {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (Array.isArray(value)) {
    return value.length;
  }
  return 0;
}

function readStringArray(value: unknown, label: string): readonly string[] {
  if (value === undefined) {
    return [];
  }
  if (!Array.isArray(value)) {
    throw new Error(`Invalid ${label}: expected array.`);
  }
  return value.filter((item): item is string => typeof item === "string");
}

function detectFailedOutput(output: string): boolean {
  const trimmed = output.trim();
  if (!trimmed) {
    return false;
  }
  const firstLine = (trimmed.split(/\r?\n/, 1)[0] ?? "").toLowerCase();
  return FAILED_OUTPUT_PREFIXES.some((prefix) => firstLine.startsWith(prefix));
}

function parseProviderSummary(raw: unknown): ProviderSummary {
  const obj = expectRecord(raw, "provider");
  return {
    name: readString(obj.name),
    model: readString(obj.model),
    label: readString(obj.label),
    availableProviders: readStringArray(obj.available_providers, "provider.available_providers"),
  };
}

function parseCheckpointSummary(raw: unknown): CheckpointSummary {
  const obj = expectRecord(raw, "checkpoint");
  if (!isCheckpointStatus(obj.status)) {
    throw new Error("Invalid checkpoint.status value.");
  }
  return {
    status: obj.status,
    availableUndos: readNumber(obj.available_undos, 0),
    gitBranch: readNullableString(obj.git_branch),
  };
}

function parseGuardrailFlag(details: Record<string, unknown>, key: GuardrailKey): boolean {
  const value = details[key];
  if (value === undefined) {
    return false;
  }
  if (typeof value !== "boolean") {
    throw new Error(`Invalid guardrails.details.${key}: expected boolean.`);
  }
  return value;
}

function parseGuardrailsSummary(raw: unknown): GuardrailsSummary {
  const obj = expectRecord(raw, "guardrails");
  const detailsObj = expectRecord(obj.details, "guardrails.details");
  const details: Readonly<Record<GuardrailKey, boolean>> = {
    path_sandboxing: parseGuardrailFlag(detailsObj, "path_sandboxing"),
    command_safety: parseGuardrailFlag(detailsObj, "command_safety"),
    secrets_redaction: parseGuardrailFlag(detailsObj, "secrets_redaction"),
    loop_detection: parseGuardrailFlag(detailsObj, "loop_detection"),
  };
  return {
    active: readNumber(obj.active, 0),
    total: readNumber(obj.total, 4),
    details,
  };
}

function parsePermissionsSummary(raw: unknown): PermissionsSummary {
  const obj = expectRecord(raw, "permissions");
  if (typeof obj.auto_approve !== "boolean") {
    throw new Error("Invalid permissions.auto_approve: expected boolean.");
  }
  return {
    mode: readString(obj.mode, "default"),
    autoApprove: obj.auto_approve,
    errors: readStringArray(obj.errors, "permissions.errors"),
  };
}

function parseSessionMetrics(raw: unknown): SessionMetrics {
  const obj = expectRecord(raw, "metrics");
  return {
    interactions: readNumber(obj.interactions, 0),
    nTurns: readNumber(obj.n_turns, 0),
    maxTurns: readNumber(obj.max_turns, 0),
    cost: readNumber(obj.cost, 0),
    maxCost: readNumber(obj.max_cost, 0),
  };
}

function parseToolCallRecord(raw: unknown, index: number): ToolCallRecord {
  const obj = expectRecord(raw, `tool_calls[${index}]`);
  const toolOutput = typeof obj.tool_output === "string" ? obj.tool_output : null;
  const status: ToolCallRecord["status"] = isToolStatus(obj.status)
    ? obj.status
    : obj.failed === true
      ? "failed"
      : obj.failed === false
        ? "done"
        : toolOutput !== null && detectFailedOutput(toolOutput)
          ? "failed"
          : "done";

  return {
    toolCallId: readString(obj.tool_call_id, `call_${index}`),
    toolName: readNonEmptyString(obj.tool_name, "tool"),
    toolArgs: isRecord(obj.tool_args) ? obj.tool_args : {},
    previewKind: isPreviewKind(obj.preview_kind) ? obj.preview_kind : "json",
    previewText: readString(obj.preview_text),
    agentName: readNonEmptyString(obj.agent_name, DEFAULT_AGENT_NAME),
    status,
    toolOutput,
    durationMs: readNullableNumber(obj.duration_ms),
  };
}

function parseHistoryEntry(raw: unknown, index: number): HistoryEntry {
  const obj = expectRecord(raw, `session.history[${index}]`);
  const speaker = obj.speaker;
  const text = readString(obj.text);
  const timestamp = readString(obj.timestamp);

  if (speaker === "user") {
    return { speaker: "user", text, timestamp };
  }
  if (speaker === "agent") {
    const rawTools = obj.tool_calls;
    if (rawTools !== undefined && !Array.isArray(rawTools)) {
      throw new Error(`Invalid session.history[${index}].tool_calls: expected array.`);
    }
    const toolCalls = rawTools ? rawTools.map((item, idx) => parseToolCallRecord(item, idx)) : [];
    return {
      speaker: "agent",
      text,
      timestamp,
      agentName: readNonEmptyString(obj.agent_name, DEFAULT_AGENT_NAME),
      toolCalls,
    };
  }
  throw new Error(`Invalid session.history[${index}].speaker: expected "user" or "agent".`);
}

function parseActiveSession(raw: unknown): ActiveSessionSnapshot {
  const obj = expectRecord(raw, "session");
  if (!Array.isArray(obj.history)) {
    throw new Error("Invalid session.history: expected array.");
  }
  return {
    sessionId: readString(obj.session_id),
    sessionsDir: readString(obj.sessions_dir),
    history: obj.history.map((entry, idx) => parseHistoryEntry(entry, idx)),
  };
}

function parsePendingApproval(raw: unknown): PendingApproval {
  const obj = expectRecord(raw, "pending_approval");
  const approvalId = readString(obj.approval_id);
  const toolName = readString(obj.tool_name);
  if (!approvalId || !toolName) {
    throw new Error("Invalid pending_approval: missing approval_id or tool_name.");
  }
  return {
    approvalId,
    toolName,
    toolArgs: isRecord(obj.tool_args) ? obj.tool_args : {},
    previewKind: isPreviewKind(obj.preview_kind) ? obj.preview_kind : "json",
    previewText: readString(obj.preview_text),
    suggestedRule: readNullableString(obj.suggested_rule),
    createdAt: readString(obj.created_at),
    agentName: readNullableString(obj.agent_name),
  };
}

function parseSavedSessionMeta(raw: unknown, index: number): SavedSessionMeta {
  const obj = expectRecord(raw, `sessions[${index}]`);
  const sessionId = readString(obj.session_id);
  if (!sessionId) {
    throw new Error(`Invalid sessions[${index}].session_id: expected non-empty string.`);
  }
  return {
    sessionId,
    valid: typeof obj.valid === "boolean" ? obj.valid : true,
    interactions: readNumber(obj.interactions, 0),
    nTurns: readNumber(obj.n_turns, 0),
    cost: readNumber(obj.cost, 0),
    startedAt: readNullableString(obj.started_at) ?? readNullableString(obj.updated_at),
    endedAt: readNullableString(obj.ended_at),
    error: readNullableString(obj.error),
  };
}

export function parseHarnessState(raw: unknown): HarnessState {
  const root = expectRecord(raw, "harness state");
  const payload = isRecord(root.state) ? root.state : root;

  if (!isRunPhase(payload.phase)) {
    throw new Error("Invalid harness state phase.");
  }
  if (!isWebTheme(payload.theme)) {
    throw new Error("Invalid harness state theme.");
  }
  if (!Array.isArray(payload.sessions)) {
    throw new Error("Invalid harness state sessions: expected array.");
  }

  const pendingApproval =
    payload.pending_approval === null || payload.pending_approval === undefined
      ? null
      : parsePendingApproval(payload.pending_approval);

  return {
    version: readNonEmptyString(payload.version, "0.1.0"),
    phase: payload.phase,
    theme: payload.theme,
    workspace: readString(payload.workspace),
    provider: parseProviderSummary(payload.provider),
    checkpoint: parseCheckpointSummary(payload.checkpoint),
    guardrails: parseGuardrailsSummary(payload.guardrails),
    permissions: parsePermissionsSummary(payload.permissions),
    metrics: parseSessionMetrics(payload.metrics),
    tools: readStringArray(payload.tools, "tools"),
    session: parseActiveSession(payload.session),
    pendingApproval,
    sessions: payload.sessions.map((item, idx) => parseSavedSessionMeta(item, idx)),
  };
}

export function parseSseEvent(eventName: string, rawPayload: unknown): SseEvent | null {
  if (!isRecord(rawPayload)) {
    return null;
  }

  switch (eventName) {
    case "status":
      return {
        kind: "status",
        phase: isRunPhase(rawPayload.phase) ? rawPayload.phase : "streaming",
        message: readString(rawPayload.message),
      };

    case "token":
      return {
        kind: "token",
        text: readString(rawPayload.text),
        agentName: readNonEmptyString(rawPayload.agent_name, DEFAULT_AGENT_NAME),
      };

    case "tool_start":
      return {
        kind: "tool_start",
        toolCallId: readString(rawPayload.tool_call_id),
        toolName: readNonEmptyString(rawPayload.tool_name, "tool"),
        toolArgs: isRecord(rawPayload.tool_args) ? rawPayload.tool_args : {},
        previewKind: isPreviewKind(rawPayload.preview_kind) ? rawPayload.preview_kind : "json",
        previewText: readString(rawPayload.preview_text),
        agentName: readNonEmptyString(rawPayload.agent_name, DEFAULT_AGENT_NAME),
      };

    case "approval_required":
      return {
        kind: "approval_required",
        approval: parsePendingApproval(rawPayload),
      };

    case "approval_resolved": {
      if (!isApprovalAction(rawPayload.action)) {
        return null;
      }
      return {
        kind: "approval_resolved",
        approvalId: readString(rawPayload.approval_id),
        action: rawPayload.action,
        reason: readNullableString(rawPayload.reason),
      };
    }

    case "tool_end": {
      const toolOutput = readString(rawPayload.tool_output);
      const failed =
        typeof rawPayload.failed === "boolean" ? rawPayload.failed : detectFailedOutput(toolOutput);
      return {
        kind: "tool_end",
        toolCallId: readString(rawPayload.tool_call_id),
        toolName: readNonEmptyString(rawPayload.tool_name, "tool"),
        toolOutput,
        failed,
        durationMs: readNullableNumber(rawPayload.duration_ms),
        agentName: readNonEmptyString(rawPayload.agent_name, DEFAULT_AGENT_NAME),
      };
    }

    case "final":
      return {
        kind: "final",
        text: readString(rawPayload.text),
        agentName: readNonEmptyString(rawPayload.agent_name, DEFAULT_AGENT_NAME),
      };

    case "error":
      return {
        kind: "error",
        message: readNonEmptyString(rawPayload.message, "Erro durante a execução do agente."),
        rollbackMessage: readNullableString(rawPayload.rollback_message),
      };

    case "done":
      return {
        kind: "done",
        state: parseHarnessState(rawPayload),
      };

    default:
      return null;
  }
}

export function parseUndoResult(raw: unknown): UndoResult {
  const obj = expectRecord(raw, "undo result");
  if (typeof obj.ok !== "boolean") {
    throw new Error("Invalid undo result: expected boolean ok.");
  }
  return {
    ok: obj.ok,
    message: readString(obj.message),
    restoredFiles: readCountField(obj.restored_files),
    removedFiles: readCountField(obj.removed_files),
    state: parseHarnessState(obj.state),
  };
}

export function parseThemeUpdateResult(raw: unknown): ThemeUpdateResult {
  const obj = expectRecord(raw, "theme update result");
  if (typeof obj.ok !== "boolean") {
    throw new Error("Invalid theme update result: expected boolean ok.");
  }
  if (!isWebTheme(obj.theme)) {
    throw new Error("Invalid theme update result: unsupported theme.");
  }
  if (typeof obj.persisted !== "boolean") {
    throw new Error("Invalid theme update result: expected boolean persisted.");
  }
  return {
    ok: obj.ok,
    theme: obj.theme,
    persisted: obj.persisted,
  };
}

function parseWorkspaceTreeNode(raw: unknown, label: string): WorkspaceTreeNode {
  const obj = expectRecord(raw, label);
  const name = readString(obj.name);
  const path = readString(obj.path);
  if (!name || !path) {
    throw new Error(`Invalid ${label}: missing name or path.`);
  }
  if (!isWorkspaceNodeKind(obj.kind)) {
    throw new Error(`Invalid ${label}.kind: expected "dir" or "file".`);
  }
  if (obj.children !== undefined && !Array.isArray(obj.children)) {
    throw new Error(`Invalid ${label}.children: expected array.`);
  }
  const children = Array.isArray(obj.children)
    ? obj.children.map((child, idx) => parseWorkspaceTreeNode(child, `${label}.children[${idx}]`))
    : [];
  return { name, path, kind: obj.kind, children };
}

export function parseWorkspaceTree(raw: unknown): WorkspaceTreeSnapshot {
  const obj = expectRecord(raw, "workspace tree");
  if (!Array.isArray(obj.entries)) {
    throw new Error("Invalid workspace tree entries: expected array.");
  }
  return {
    rootName: readString(obj.root_name),
    workspace: readString(obj.workspace),
    entries: obj.entries.map((item, idx) => parseWorkspaceTreeNode(item, `entries[${idx}]`)),
  };
}
