import type {
  ApprovalAction,
  HarnessState,
  SseEvent,
  ThemeUpdateResult,
  UndoResult,
  WebTheme,
  WorkspaceTreeSnapshot,
} from "../models/harnessTypes";
import {
  parseHarnessState,
  parseSseEvent,
  parseThemeUpdateResult,
  parseUndoResult,
  parseWorkspaceTree,
} from "../models/parsers";

export type FetchLike = typeof fetch;

export interface HarnessApiClient {
  fetchState(): Promise<HarnessState>;
  fetchWorkspaceTree(): Promise<WorkspaceTreeSnapshot>;
  createNewSession(): Promise<HarnessState>;
  selectSession(sessionId: string): Promise<HarnessState>;
  updateTheme(theme: WebTheme): Promise<ThemeUpdateResult>;
  updateAutoApprove(enabled: boolean): Promise<HarnessState>;
  updateProvider(provider: string, model: string | null): Promise<HarnessState>;
  updateWorkspace(workspace: string): Promise<HarnessState>;
  executeUndo(): Promise<UndoResult>;
  submitApproval(approvalId: string, action: ApprovalAction, reason?: string): Promise<void>;
  streamChat(message: string, onEvent: (event: SseEvent) => void, signal?: AbortSignal): Promise<void>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function extractErrorMessage(rawText: string, status: number): string {
  const trimmed = rawText.trim();
  if (!trimmed) {
    return `HTTP ${status}`;
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (isRecord(parsed)) {
      const errorKeys: readonly string[] = ["detail", "error", "message"];
      for (const key of errorKeys) {
        const candidate = parsed[key];
        if (typeof candidate === "string" && candidate.trim().length > 0) {
          return candidate;
        }
      }
    }
  } catch {
    return trimmed;
  }
  return trimmed;
}

async function requestJson(
  fetchFn: FetchLike,
  url: string,
  init: RequestInit = {},
): Promise<unknown> {
  const response = await fetchFn(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init.headers,
    },
  });
  const text = await response.text();
  if (!response.ok) {
    throw new Error(extractErrorMessage(text, response.status));
  }
  if (!text.trim()) {
    return {};
  }
  try {
    const parsed: unknown = JSON.parse(text);
    return parsed;
  } catch {
    throw new Error(`Invalid JSON response from ${url}.`);
  }
}

function dispatchSseBlock(rawBlock: string, onEvent: (event: SseEvent) => void): void {
  const lines = rawBlock.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim() || "message";
    } else if (line.startsWith("data:")) {
      const rawValue = line.slice(5);
      dataLines.push(rawValue.startsWith(" ") ? rawValue.slice(1) : rawValue);
    }
  }

  if (dataLines.length === 0) {
    return;
  }

  const joined = dataLines.join("\n");
  let payload: unknown;
  try {
    const parsed: unknown = JSON.parse(joined);
    payload = parsed;
  } catch {
    payload = { text: joined };
  }

  const parsedEvent = parseSseEvent(eventName, payload);
  if (parsedEvent !== null) {
    onEvent(parsedEvent);
  }
}

async function consumeSseReader(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  onEvent: (event: SseEvent) => void,
): Promise<void> {
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (value) {
        buffer += decoder.decode(value, { stream: !done });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() ?? "";
        for (const block of parts) {
          if (block.trim().length > 0) {
            dispatchSseBlock(block, onEvent);
          }
        }
      }
      if (done) {
        buffer += decoder.decode();
        for (const trailing of buffer.split(/\r?\n\r?\n/)) {
          if (trailing.trim().length > 0) {
            dispatchSseBlock(trailing, onEvent);
          }
        }
        break;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export function createHarnessApi(fetchImpl?: FetchLike): HarnessApiClient {
  const fetchFn: FetchLike = fetchImpl ?? ((input, init) => globalThis.fetch(input, init));

  return {
    async fetchState(): Promise<HarnessState> {
      const raw = await requestJson(fetchFn, "/api/state");
      return parseHarnessState(raw);
    },

    async fetchWorkspaceTree(): Promise<WorkspaceTreeSnapshot> {
      const raw = await requestJson(fetchFn, "/api/workspace/tree");
      return parseWorkspaceTree(raw);
    },

    async createNewSession(): Promise<HarnessState> {
      const raw = await requestJson(fetchFn, "/api/sessions/new", { method: "POST" });
      return parseHarnessState(raw);
    },

    async selectSession(sessionId: string): Promise<HarnessState> {
      const raw = await requestJson(
        fetchFn,
        `/api/sessions/${encodeURIComponent(sessionId)}/select`,
        { method: "POST" },
      );
      return parseHarnessState(raw);
    },

    async updateTheme(theme: WebTheme): Promise<ThemeUpdateResult> {
      const raw = await requestJson(fetchFn, "/api/settings/theme", {
        method: "POST",
        body: JSON.stringify({ theme }),
      });
      return parseThemeUpdateResult(raw);
    },

    async updateAutoApprove(enabled: boolean): Promise<HarnessState> {
      const raw = await requestJson(fetchFn, "/api/settings/auto-approve", {
        method: "POST",
        body: JSON.stringify({ enabled }),
      });
      return parseHarnessState(raw);
    },

    async updateProvider(provider: string, model: string | null): Promise<HarnessState> {
      const raw = await requestJson(fetchFn, "/api/settings/provider", {
        method: "POST",
        body: JSON.stringify({ provider, model }),
      });
      return parseHarnessState(raw);
    },

    async updateWorkspace(workspace: string): Promise<HarnessState> {
      const raw = await requestJson(fetchFn, "/api/settings/workspace", {
        method: "POST",
        body: JSON.stringify({ workspace }),
      });
      return parseHarnessState(raw);
    },

    async executeUndo(): Promise<UndoResult> {
      const raw = await requestJson(fetchFn, "/api/undo", { method: "POST" });
      return parseUndoResult(raw);
    },

    async submitApproval(
      approvalId: string,
      action: ApprovalAction,
      reason?: string,
    ): Promise<void> {
      const trimmedReason = reason?.trim();
      const body =
        trimmedReason && trimmedReason.length > 0 ? { action, reason: trimmedReason } : { action };
      await requestJson(fetchFn, `/api/approvals/${encodeURIComponent(approvalId)}`, {
        method: "POST",
        body: JSON.stringify(body),
      });
    },

    async streamChat(
      message: string,
      onEvent: (event: SseEvent) => void,
      signal?: AbortSignal,
    ): Promise<void> {
      const response = await fetchFn("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
        signal,
      });
      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(extractErrorMessage(errorText, response.status));
      }
      if (!response.body) {
        throw new Error("Stream SSE indisponível na resposta do servidor.");
      }
      await consumeSseReader(response.body.getReader(), onEvent);
    },
  };
}
