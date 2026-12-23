import { describe, expect, it } from "vitest";
import {
  parseHarnessState,
  parseSseEvent,
  parseThemeUpdateResult,
  parseUndoResult,
  parseWorkspaceTree,
} from "../models/parsers";

function buildRawSnapshot(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    version: "0.2.0",
    phase: "idle",
    theme: "dark",
    workspace: "/repo/my_harness",
    provider: {
      name: "gemini",
      model: "gemini-2.5-flash",
      label: "GeminiProvider (gemini-2.5-flash)",
      available_providers: ["gemini", "grok", "openai", "deepseek", "ollama"],
    },
    checkpoint: {
      status: "ativo",
      available_undos: 2,
      git_branch: "main",
    },
    guardrails: {
      active: 3,
      total: 4,
      details: {
        path_sandboxing: true,
        command_safety: true,
        secrets_redaction: true,
        loop_detection: false,
      },
    },
    permissions: {
      mode: "default",
      auto_approve: false,
      errors: [],
    },
    metrics: {
      interactions: 1,
      n_turns: 3,
      max_turns: 25,
      cost: 0.0042,
      max_cost: 2.5,
    },
    tools: ["bash", "read_file", "write_file"],
    session: {
      session_id: "session_20261221_120000",
      sessions_dir: "/home/user/.myhns/sessions/demo",
      history: [
        {
          speaker: "user",
          text: "Explique a arquitetura",
          timestamp: "2026-12-21T12:00:01",
        },
        {
          speaker: "agent",
          text: "Aqui está o resumo.",
          timestamp: "2026-12-21T12:00:05",
          agent_name: "SWE-Agent",
          tool_calls: [
            {
              tool_call_id: "call_1",
              tool_name: "read_file",
              tool_args: { path: "README.md" },
              preview_kind: "json",
              preview_text: '{"path": "README.md"}',
              agent_name: "SWE-Agent",
              tool_output: "# my_harness",
              failed: false,
              duration_ms: 145,
            },
          ],
        },
      ],
    },
    pending_approval: null,
    sessions: [
      {
        session_id: "session_20261221_120000",
        updated_at: "2026-12-21T12:00:05",
        n_turns: 3,
        interactions: 1,
        valid: true,
      },
    ],
    ...overrides,
  };
}

describe("parseHarnessState", () => {
  it("parses a full web_ui.py snapshot into typed HarnessState", () => {
    const state = parseHarnessState(buildRawSnapshot());

    expect(state.version).toBe("0.2.0");
    expect(state.phase).toBe("idle");
    expect(state.theme).toBe("dark");
    expect(state.workspace).toBe("/repo/my_harness");
    expect(state.provider.availableProviders).toEqual(["gemini", "grok", "openai", "deepseek", "ollama"]);
    expect(state.checkpoint).toEqual({ status: "ativo", availableUndos: 2, gitBranch: "main" });
    expect(state.tools).toEqual(["bash", "read_file", "write_file"]);
    expect(state.guardrails.details).toEqual({
      path_sandboxing: true,
      command_safety: true,
      secrets_redaction: true,
      loop_detection: false,
    });
    expect(state.permissions).toEqual({ mode: "default", autoApprove: false, errors: [] });
    expect(state.metrics).toEqual({
      interactions: 1,
      nTurns: 3,
      maxTurns: 25,
      cost: 0.0042,
      maxCost: 2.5,
    });
    expect(state.session.history).toHaveLength(2);
    expect(state.session.history[0]).toEqual({
      speaker: "user",
      text: "Explique a arquitetura",
      timestamp: "2026-12-21T12:00:01",
    });
    const agentEntry = state.session.history[1];
    expect(agentEntry?.speaker).toBe("agent");
    if (agentEntry?.speaker === "agent") {
      expect(agentEntry.toolCalls[0]).toMatchObject({
        toolCallId: "call_1",
        toolName: "read_file",
        status: "done",
        toolOutput: "# my_harness",
        durationMs: 145,
      });
    }
    expect(state.sessions[0]).toMatchObject({
      sessionId: "session_20261221_120000",
      valid: true,
      interactions: 1,
      nTurns: 3,
      startedAt: "2026-12-21T12:00:05",
    });
  });

  it("unwraps envelope payloads of shape { ok, state }", () => {
    const state = parseHarnessState({ ok: true, state: buildRawSnapshot({ theme: "colorblind" }) });
    expect(state.theme).toBe("colorblind");
  });

  it("parses pending_approval when present", () => {
    const state = parseHarnessState(
      buildRawSnapshot({
        phase: "awaiting_approval",
        pending_approval: {
          approval_id: "appr_123",
          tool_name: "bash",
          tool_args: { cmd: "pytest" },
          preview_kind: "command",
          preview_text: "pytest",
          suggested_rule: "bash(pytest*)",
          created_at: "2026-12-21T12:01:00",
          agent_name: "Reviewer",
        },
      }),
    );

    expect(state.phase).toBe("awaiting_approval");
    expect(state.pendingApproval).toEqual({
      approvalId: "appr_123",
      toolName: "bash",
      toolArgs: { cmd: "pytest" },
      previewKind: "command",
      previewText: "pytest",
      suggestedRule: "bash(pytest*)",
      createdAt: "2026-12-21T12:01:00",
      agentName: "Reviewer",
    });
  });

  it("defaults missing tools to empty array and missing git_branch / duration_ms to null", () => {
    const raw = buildRawSnapshot({
      checkpoint: { status: "indisponível", available_undos: 0 },
      session: {
        session_id: "s_defaults",
        sessions_dir: "/tmp",
        history: [
          {
            speaker: "agent",
            text: "ok",
            timestamp: "2026-12-21T12:00:00",
            tool_calls: [{ tool_call_id: "c0", tool_name: "read_file", tool_output: "hi" }],
          },
        ],
      },
    });
    delete raw.tools;
    const state = parseHarnessState(raw);
    expect(state.tools).toEqual([]);
    expect(state.checkpoint.gitBranch).toBeNull();
    const first = state.session.history[0];
    expect(first?.speaker).toBe("agent");
    if (first?.speaker === "agent") {
      expect(first.toolCalls[0]?.durationMs).toBeNull();
    }
  });

  it("throws on malformed root, invalid phase, invalid theme, or invalid history speaker", () => {
    expect(() => parseHarnessState(null)).toThrow();
    expect(() => parseHarnessState(buildRawSnapshot({ phase: "unknown" }))).toThrow();
    expect(() => parseHarnessState(buildRawSnapshot({ theme: "neon" }))).toThrow();
    expect(() =>
      parseHarnessState(
        buildRawSnapshot({
          session: {
            session_id: "s1",
            sessions_dir: "/tmp",
            history: [{ speaker: "system", text: "invalid", timestamp: "" }],
          },
        }),
      ),
    ).toThrow();
  });
});

describe("parseSseEvent", () => {
  it("parses every supported SSE event variant", () => {
    expect(parseSseEvent("status", { phase: "streaming", message: "Executando..." })).toEqual({
      kind: "status",
      phase: "streaming",
      message: "Executando...",
    });

    expect(parseSseEvent("token", { text: "Olá", agent_name: "SWE-Agent" })).toEqual({
      kind: "token",
      text: "Olá",
      agentName: "SWE-Agent",
    });

    expect(
      parseSseEvent("tool_start", {
        tool_call_id: "c1",
        tool_name: "bash",
        tool_args: { cmd: "ls" },
        preview_kind: "command",
        preview_text: "ls",
        agent_name: "SWE-Agent",
      }),
    ).toEqual({
      kind: "tool_start",
      toolCallId: "c1",
      toolName: "bash",
      toolArgs: { cmd: "ls" },
      previewKind: "command",
      previewText: "ls",
      agentName: "SWE-Agent",
    });

    expect(
      parseSseEvent("approval_required", {
        approval_id: "a1",
        tool_name: "write_file",
        tool_args: { path: "a.ts" },
        preview_kind: "diff",
        preview_text: "+hello",
        suggested_rule: null,
        created_at: "2026-12-21T12:00:00",
        agent_name: null,
      }),
    ).toEqual({
      kind: "approval_required",
      approval: {
        approvalId: "a1",
        toolName: "write_file",
        toolArgs: { path: "a.ts" },
        previewKind: "diff",
        previewText: "+hello",
        suggestedRule: null,
        createdAt: "2026-12-21T12:00:00",
        agentName: null,
      },
    });

    expect(
      parseSseEvent("approval_resolved", {
        approval_id: "a1",
        action: "reject",
        reason: "não executar",
      }),
    ).toEqual({
      kind: "approval_resolved",
      approvalId: "a1",
      action: "reject",
      reason: "não executar",
    });

    expect(
      parseSseEvent("tool_end", {
        tool_call_id: "c1",
        tool_name: "bash",
        tool_output: "ERRO: falhou",
        duration_ms: 320,
        agent_name: "SWE-Agent",
      }),
    ).toEqual({
      kind: "tool_end",
      toolCallId: "c1",
      toolName: "bash",
      toolOutput: "ERRO: falhou",
      failed: true,
      durationMs: 320,
      agentName: "SWE-Agent",
    });

    expect(
      parseSseEvent("tool_end", {
        tool_call_id: "c2",
        tool_name: "read_file",
        tool_output: "ok",
        failed: false,
      }),
    ).toEqual({
      kind: "tool_end",
      toolCallId: "c2",
      toolName: "read_file",
      toolOutput: "ok",
      failed: false,
      durationMs: null,
      agentName: "SWE-Agent",
    });

    expect(parseSseEvent("final", { text: "Pronto", agent_name: "SWE-Agent" })).toEqual({
      kind: "final",
      text: "Pronto",
      agentName: "SWE-Agent",
    });

    expect(
      parseSseEvent("error", {
        message: "Limite atingido",
        rollback_message: "Workspace restaurado",
      }),
    ).toEqual({
      kind: "error",
      message: "Limite atingido",
      rollbackMessage: "Workspace restaurado",
    });

    const doneEvent = parseSseEvent("done", { state: buildRawSnapshot() });
    expect(doneEvent?.kind).toBe("done");
    if (doneEvent?.kind === "done") {
      expect(doneEvent.state.session.sessionId).toBe("session_20261221_120000");
    }
  });

  it("returns null for unknown events, non-object payloads, or invalid approval actions", () => {
    expect(parseSseEvent("ping", {})).toBeNull();
    expect(parseSseEvent("token", "not-an-object")).toBeNull();
    expect(parseSseEvent("approval_resolved", { approval_id: "a1", action: "maybe" })).toBeNull();
  });
});

describe("parseUndoResult & parseThemeUpdateResult", () => {
  it("parses undo results including embedded state", () => {
    const result = parseUndoResult({
      ok: true,
      message: "Checkpoint revertido.",
      restored_files: 2,
      removed_files: 1,
      state: buildRawSnapshot({ checkpoint: { status: "ativo", available_undos: 1 } }),
    });

    expect(result.ok).toBe(true);
    expect(result.restoredFiles).toBe(2);
    expect(result.removedFiles).toBe(1);
    expect(result.state.checkpoint.availableUndos).toBe(1);
  });

  it("parses theme update results and rejects invalid themes", () => {
    expect(parseThemeUpdateResult({ ok: true, theme: "light", persisted: true })).toEqual({
      ok: true,
      theme: "light",
      persisted: true,
    });
    expect(() => parseThemeUpdateResult({ ok: true, theme: "retro", persisted: true })).toThrow();
  });
});

describe("parseWorkspaceTree", () => {
  it("recursively parses directory and file nodes", () => {
    const tree = parseWorkspaceTree({
      root_name: "my_harness",
      workspace: "/repo/my_harness",
      entries: [
        {
          name: "src",
          path: "src",
          kind: "dir",
          children: [
            { name: "app.ts", path: "src/app.ts", kind: "file", children: [] },
          ],
        },
        { name: "README.md", path: "README.md", kind: "file", children: [] },
      ],
    });

    expect(tree).toEqual({
      rootName: "my_harness",
      workspace: "/repo/my_harness",
      entries: [
        {
          name: "src",
          path: "src",
          kind: "dir",
          children: [{ name: "app.ts", path: "src/app.ts", kind: "file", children: [] }],
        },
        { name: "README.md", path: "README.md", kind: "file", children: [] },
      ],
    });
  });

  it("rejects malformed workspace tree payloads", () => {
    expect(() => parseWorkspaceTree(null)).toThrow();
    expect(() => parseWorkspaceTree({ root_name: "ws", workspace: "/ws", entries: "bad" })).toThrow();
    expect(() =>
      parseWorkspaceTree({
        root_name: "ws",
        workspace: "/ws",
        entries: [{ name: "a", path: "a", kind: "symlink", children: [] }],
      }),
    ).toThrow();
    expect(() =>
      parseWorkspaceTree({
        root_name: "ws",
        workspace: "/ws",
        entries: [{ name: "src", path: "src", kind: "dir", children: "invalid" }],
      }),
    ).toThrow();
  });
});
