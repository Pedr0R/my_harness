export const WEB_THEMES = ["dark", "light", "colorblind"] as const;
export type WebTheme = (typeof WEB_THEMES)[number];

export const RUN_PHASES = ["idle", "streaming", "awaiting_approval"] as const;
export type RunPhase = (typeof RUN_PHASES)[number];

export const APPROVAL_ACTIONS = ["approve", "reject", "approve_all"] as const;
export type ApprovalAction = (typeof APPROVAL_ACTIONS)[number];

export const PREVIEW_KINDS = ["command", "diff", "json"] as const;
export type PreviewKind = (typeof PREVIEW_KINDS)[number];

export const GUARDRAIL_KEYS = [
  "path_sandboxing",
  "command_safety",
  "secrets_redaction",
  "loop_detection",
] as const;
export type GuardrailKey = (typeof GUARDRAIL_KEYS)[number];

export const PIPELINE_STAGES = [
  "prompt",
  "thought",
  "tool",
  "verification",
  "completed",
] as const;
export type PipelineStageKey = (typeof PIPELINE_STAGES)[number];

export const DEFAULT_AGENT_NAME = "SWE-Agent";

export interface ExecutionPipelineState {
  readonly activeStage: PipelineStageKey;
  readonly activeToolName: string | null;
}

export interface WorkspaceTreeNode {
  readonly name: string;
  readonly path: string;
  readonly kind: "dir" | "file";
  readonly children: readonly WorkspaceTreeNode[];
}

export interface WorkspaceTreeSnapshot {
  readonly rootName: string;
  readonly workspace: string;
  readonly entries: readonly WorkspaceTreeNode[];
}

export interface ProviderSummary {
  readonly name: string;
  readonly model: string;
  readonly label: string;
  readonly availableProviders: readonly string[];
}

export interface CheckpointSummary {
  readonly status: "ativo" | "indisponível" | "desabilitado";
  readonly availableUndos: number;
  readonly gitBranch: string | null;
}

export interface GuardrailsSummary {
  readonly active: number;
  readonly total: number;
  readonly details: Readonly<Record<GuardrailKey, boolean>>;
}

export interface PermissionsSummary {
  readonly mode: string;
  readonly autoApprove: boolean;
  readonly errors: readonly string[];
}

export interface SessionMetrics {
  readonly interactions: number;
  readonly nTurns: number;
  readonly maxTurns: number;
  readonly cost: number;
  readonly maxCost: number;
}

export interface ToolCallRecord {
  readonly toolCallId: string;
  readonly toolName: string;
  readonly toolArgs: Readonly<Record<string, unknown>>;
  readonly previewKind: PreviewKind;
  readonly previewText: string;
  readonly agentName: string;
  readonly status: "running" | "done" | "failed";
  readonly toolOutput: string | null;
  readonly durationMs: number | null;
}

export interface SavedSessionMeta {
  readonly sessionId: string;
  readonly valid: boolean;
  readonly interactions: number;
  readonly nTurns: number;
  readonly cost: number;
  readonly startedAt: string | null;
  readonly endedAt: string | null;
  readonly error: string | null;
}

export type HistoryEntry =
  | {
      readonly speaker: "user";
      readonly text: string;
      readonly timestamp: string;
    }
  | {
      readonly speaker: "agent";
      readonly text: string;
      readonly timestamp: string;
      readonly agentName: string;
      readonly toolCalls: readonly ToolCallRecord[];
    };

export interface ActiveSessionSnapshot {
  readonly sessionId: string;
  readonly sessionsDir: string;
  readonly history: readonly HistoryEntry[];
}

export interface PendingApproval {
  readonly approvalId: string;
  readonly toolName: string;
  readonly toolArgs: Readonly<Record<string, unknown>>;
  readonly previewKind: PreviewKind;
  readonly previewText: string;
  readonly suggestedRule: string | null;
  readonly createdAt: string;
  readonly agentName: string | null;
}

export interface HarnessState {
  readonly version: string;
  readonly phase: RunPhase;
  readonly theme: WebTheme;
  readonly workspace: string;
  readonly provider: ProviderSummary;
  readonly checkpoint: CheckpointSummary;
  readonly guardrails: GuardrailsSummary;
  readonly permissions: PermissionsSummary;
  readonly metrics: SessionMetrics;
  readonly tools: readonly string[];
  readonly session: ActiveSessionSnapshot;
  readonly pendingApproval: PendingApproval | null;
  readonly sessions: readonly SavedSessionMeta[];
}

export type LiveTurnSegment =
  | { readonly kind: "markdown"; readonly id: string; readonly text: string }
  | { readonly kind: "tool"; readonly id: string; readonly tool: ToolCallRecord }
  | { readonly kind: "error"; readonly id: string; readonly message: string };

export interface LiveAssistantTurn {
  readonly id: string;
  readonly userPrompt: string;
  readonly agentName: string;
  readonly thinkingLabel: string | null;
  readonly segments: readonly LiveTurnSegment[];
  readonly footer: string | null;
}

export type SseEvent =
  | { readonly kind: "status"; readonly phase: RunPhase; readonly message: string }
  | { readonly kind: "token"; readonly text: string; readonly agentName: string }
  | {
      readonly kind: "tool_start";
      readonly toolCallId: string;
      readonly toolName: string;
      readonly toolArgs: Readonly<Record<string, unknown>>;
      readonly previewKind: PreviewKind;
      readonly previewText: string;
      readonly agentName: string;
    }
  | { readonly kind: "approval_required"; readonly approval: PendingApproval }
  | {
      readonly kind: "approval_resolved";
      readonly approvalId: string;
      readonly action: ApprovalAction;
      readonly reason: string | null;
    }
  | {
      readonly kind: "tool_end";
      readonly toolCallId: string;
      readonly toolName: string;
      readonly toolOutput: string;
      readonly failed: boolean;
      readonly durationMs: number | null;
      readonly agentName: string;
    }
  | { readonly kind: "final"; readonly text: string; readonly agentName: string }
  | {
      readonly kind: "error";
      readonly message: string;
      readonly rollbackMessage: string | null;
    }
  | { readonly kind: "done"; readonly state: HarnessState };

export interface UndoResult {
  readonly ok: boolean;
  readonly message: string;
  readonly restoredFiles: number;
  readonly removedFiles: number;
  readonly state: HarnessState;
}

export interface ThemeUpdateResult {
  readonly ok: boolean;
  readonly theme: WebTheme;
  readonly persisted: boolean;
}

export type ToastKind = "info" | "success" | "warning" | "error";

export interface ToastNotice {
  readonly id: string;
  readonly title: string;
  readonly detail: string;
  readonly kind: ToastKind;
}

export interface DesktopBridge {
  readonly isDesktop: true;
  readonly platform: string;
  readonly electronVersion: string;
  selectWorkspaceFolder: () => Promise<string | null>;
  openExternal: (url: string) => Promise<void>;
}

declare global {
  interface Window {
    myhnsDesktop?: DesktopBridge;
  }
}
