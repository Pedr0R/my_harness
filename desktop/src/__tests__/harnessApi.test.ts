import { describe, expect, it, vi } from "vitest";
import type { SseEvent } from "../models/harnessTypes";
import { createHarnessApi, type FetchLike } from "../services/harnessApi";

function makeSnapshotPayload(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    version: "0.1.0",
    phase: "idle",
    theme: "dark",
    workspace: "/ws/project",
    provider: {
      name: "gemini",
      model: "gemini-2.5-flash",
      label: "Gemini (gemini-2.5-flash)",
      available_providers: ["gemini", "openai"],
    },
    checkpoint: { status: "ativo", available_undos: 1 },
    guardrails: {
      active: 4,
      total: 4,
      details: {
        path_sandboxing: true,
        command_safety: true,
        secrets_redaction: true,
        loop_detection: true,
      },
    },
    permissions: { mode: "default", auto_approve: false, errors: [] },
    metrics: { interactions: 0, n_turns: 0, max_turns: 20, cost: 0, max_cost: 5 },
    session: { session_id: "session_1", sessions_dir: "/tmp/sessions", history: [] },
    pending_approval: null,
    sessions: [],
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function chunkedSseResponse(chunks: readonly Uint8Array[]): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(chunk);
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("createHarnessApi", () => {
  it("fetches and parses state and unwraps envelope responses for settings endpoints", async () => {
    const fetchMock = vi.fn<FetchLike>(async (input, init) => {
      const url = String(input);
      if (url === "/api/state") {
        return jsonResponse(makeSnapshotPayload());
      }
      if (url === "/api/settings/auto-approve" && init?.method === "POST") {
        return jsonResponse({
          ok: true,
          state: makeSnapshotPayload({
            permissions: { mode: "auto", auto_approve: true, errors: [] },
          }),
        });
      }
      if (url === "/api/settings/theme" && init?.method === "POST") {
        return jsonResponse({ ok: true, theme: "light", persisted: true });
      }
      if (url === "/api/sessions/session%201%2F2/select" && init?.method === "POST") {
        return jsonResponse(
          makeSnapshotPayload({
            session: { session_id: "session 1/2", sessions_dir: "/tmp", history: [] },
          }),
        );
      }
      if (url === "/api/undo" && init?.method === "POST") {
        return jsonResponse({
          ok: true,
          message: "Revertido",
          restored_files: 1,
          removed_files: 0,
          state: makeSnapshotPayload({ checkpoint: { status: "ativo", available_undos: 0 } }),
        });
      }
      return jsonResponse({ detail: "Not found" }, 404);
    });

    const api = createHarnessApi(fetchMock);

    const state = await api.fetchState();
    expect(state.session.sessionId).toBe("session_1");

    const updatedAuto = await api.updateAutoApprove(true);
    expect(updatedAuto.permissions.autoApprove).toBe(true);

    const themeRes = await api.updateTheme("light");
    expect(themeRes).toEqual({ ok: true, theme: "light", persisted: true });

    const selected = await api.selectSession("session 1/2");
    expect(selected.session.sessionId).toBe("session 1/2");

    const undo = await api.executeUndo();
    expect(undo.ok).toBe(true);
    expect(undo.restoredFiles).toBe(1);
    expect(undo.state.checkpoint.availableUndos).toBe(0);
  });

  it("extracts server error detail on non-OK HTTP responses", async () => {
    const fetchMock = vi.fn<FetchLike>(async () =>
      jsonResponse({ detail: "Agente ocupado no momento." }, 409),
    );
    const api = createHarnessApi(fetchMock);

    await expect(api.createNewSession()).rejects.toThrow("Agente ocupado no momento.");
  });

  it("submits approval decisions with URL-encoded id and optional trimmed reason", async () => {
    let capturedUrl = "";
    let capturedBody = "";
    const fetchMock = vi.fn<FetchLike>(async (input, init) => {
      capturedUrl = String(input);
      capturedBody = String(init?.body ?? "");
      return jsonResponse({ ok: true, action: "reject" });
    });

    const api = createHarnessApi(fetchMock);
    await api.submitApproval("appr/1", "reject", "  não permitido  ");

    expect(capturedUrl).toBe("/api/approvals/appr%2F1");
    expect(JSON.parse(capturedBody)).toEqual({ action: "reject", reason: "não permitido" });
  });

  it("parses SSE events split across arbitrary byte chunks and multibyte UTF-8 boundaries", async () => {
    const encoder = new TextEncoder();
    const donePayload = JSON.stringify({ state: makeSnapshotPayload() });
    const fullSse =
      `event: status\ndata: {"phase":"streaming","message":"Iniciando"}\n\n` +
      `event: token\ndata: {"text":"Olá 🚀","agent_name":"SWE-Agent"}\n\n` +
      `: keepalive comment\n\n` +
      `event: unknown_event\ndata: {"ignored":true}\n\n` +
      `event: done\ndata: ${donePayload}\n\n`;

    const bytes = encoder.encode(fullSse);
    const chunks: Uint8Array[] = [];
    for (let offset = 0; offset < bytes.length; offset += 7) {
      chunks.push(bytes.slice(offset, offset + 7));
    }

    const fetchMock = vi.fn<FetchLike>(async () => chunkedSseResponse(chunks));
    const api = createHarnessApi(fetchMock);

    const received: SseEvent[] = [];
    await api.streamChat("oi", (event) => {
      received.push(event);
    });

    expect(received.map((e) => e.kind)).toEqual(["status", "token", "done"]);
    expect(received[1]).toEqual({
      kind: "token",
      text: "Olá 🚀",
      agentName: "SWE-Agent",
    });
  });

  it("fetches and parses /api/workspace/tree", async () => {
    const fetchMock = vi.fn<FetchLike>(async (input) => {
      if (String(input) === "/api/workspace/tree") {
        return jsonResponse({
          root_name: "project",
          workspace: "/ws/project",
          entries: [
            {
              name: "src",
              path: "src",
              kind: "dir",
              children: [{ name: "index.ts", path: "src/index.ts", kind: "file", children: [] }],
            },
          ],
        });
      }
      return jsonResponse({ detail: "Not found" }, 404);
    });

    const api = createHarnessApi(fetchMock);
    const tree = await api.fetchWorkspaceTree();
    expect(tree).toEqual({
      rootName: "project",
      workspace: "/ws/project",
      entries: [
        {
          name: "src",
          path: "src",
          kind: "dir",
          children: [{ name: "index.ts", path: "src/index.ts", kind: "file", children: [] }],
        },
      ],
    });
  });

  it("forwards AbortSignal to fetch during streamChat", async () => {
    let capturedSignal: AbortSignal | null | undefined;
    const controller = new AbortController();
    const fetchMock = vi.fn<FetchLike>(async (_input, init) => {
      capturedSignal = init?.signal;
      if (init?.signal?.aborted) {
        const abortError = new Error("The operation was aborted.");
        abortError.name = "AbortError";
        throw abortError;
      }
      return chunkedSseResponse([]);
    });

    const api = createHarnessApi(fetchMock);
    await api.streamChat("hello", () => undefined, controller.signal);
    expect(capturedSignal).toBe(controller.signal);

    controller.abort();
    await expect(api.streamChat("hello", () => undefined, controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
  });
});
