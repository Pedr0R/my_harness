import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DEFAULT_AGENT_NAME,
  WEB_THEMES,
  type ApprovalAction,
  type ExecutionPipelineState,
  type HarnessState,
  type LiveAssistantTurn,
  type SseEvent,
  type ToastKind,
  type ToastNotice,
  type WebTheme,
  type WorkspaceTreeSnapshot,
} from "../models/harnessTypes";
import { createHarnessApi, type HarnessApiClient } from "../services/harnessApi";
import {
  applyResolvedApprovalState,
  applyStreamEventToTurn,
  deriveExecutionPipeline,
  formatUndoDetail,
} from "./turnReducers";

export { deriveExecutionPipeline } from "./turnReducers";

export interface UseHarnessSessionReturn {
  readonly harnessState: HarnessState | null;
  readonly workspaceTree: WorkspaceTreeSnapshot | null;
  readonly pipeline: ExecutionPipelineState;
  readonly theme: WebTheme;
  readonly liveTurn: LiveAssistantTurn | null;
  readonly isStreaming: boolean;
  readonly submittingApproval: boolean;
  readonly providerFeedback: { readonly message: string; readonly kind: "ok" | "error" } | null;
  readonly toasts: readonly ToastNotice[];
  readonly sendMessage: (rawMessage: string) => Promise<void>;
  readonly stopStreaming: () => void;
  readonly submitApproval: (action: ApprovalAction, reason?: string) => Promise<void>;
  readonly createNewSession: () => Promise<void>;
  readonly selectSession: (sessionId: string) => Promise<void>;
  readonly updateTheme: (nextTheme: WebTheme) => Promise<void>;
  readonly toggleAutoApprove: () => Promise<void>;
  readonly applyProvider: (provider: string, model: string) => Promise<void>;
  readonly switchWorkspace: (workspacePath: string) => Promise<void>;
  readonly refreshWorkspaceTree: () => Promise<void>;
  readonly executeUndo: () => Promise<void>;
  readonly notify: (title: string, detail: string, kind?: ToastKind) => void;
}

const THEME_STORAGE_KEY = "myhns-theme";
const TOAST_DISMISS_MS = 4500;

function isWebTheme(value: string): value is WebTheme {
  return value === "dark" || value === "light" || value === "colorblind";
}

function readStoredTheme(): WebTheme {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    return saved && isWebTheme(saved) ? saved : "dark";
  } catch {
    return "dark";
  }
}

function formatErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isAbortError(error: unknown, signal: AbortSignal): boolean {
  return signal.aborted || (error instanceof Error && error.name === "AbortError");
}

export function useHarnessSession(api?: HarnessApiClient): UseHarnessSessionReturn {
  const client = useMemo<HarnessApiClient>(() => api ?? createHarnessApi(), [api]);

  const [harnessState, setHarnessState] = useState<HarnessState | null>(null);
  const [workspaceTree, setWorkspaceTree] = useState<WorkspaceTreeSnapshot | null>(null);
  const [theme, setTheme] = useState<WebTheme>(readStoredTheme);
  const [liveTurn, setLiveTurn] = useState<LiveAssistantTurn | null>(null);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [submittingApproval, setSubmittingApproval] = useState<boolean>(false);
  const [providerFeedback, setProviderFeedback] = useState<{
    readonly message: string;
    readonly kind: "ok" | "error";
  } | null>(null);
  const [toasts, setToasts] = useState<readonly ToastNotice[]>([]);

  const stateRef = useRef<HarnessState | null>(null);
  const streamingRef = useRef<boolean>(false);
  const streamAbortRef = useRef<AbortController | null>(null);
  const idCounterRef = useRef<number>(0);
  const toastTimersRef = useRef<Set<ReturnType<typeof setTimeout>>>(new Set());

  stateRef.current = harnessState;
  streamingRef.current = isStreaming;

  const pipeline = useMemo<ExecutionPipelineState>(
    () => deriveExecutionPipeline(harnessState, liveTurn, isStreaming),
    [harnessState, liveTurn, isStreaming],
  );

  const nextId = useCallback((prefix: string): string => {
    idCounterRef.current += 1;
    return `${prefix}_${idCounterRef.current}`;
  }, []);

  const hydrateState = useCallback((nextState: HarnessState, clearTurn = false): void => {
    if (clearTurn) setLiveTurn(null);
    setHarnessState(nextState);
    setTheme(nextState.theme);
  }, []);

  const notify = useCallback(
    (title: string, detail: string, kind: ToastKind = "info"): void => {
      const id = nextId("toast");
      setToasts((prev) => [...prev, { id, title, detail, kind }]);
      const timer = setTimeout(() => {
        toastTimersRef.current.delete(timer);
        setToasts((prev) => prev.filter((item) => item.id !== id));
      }, TOAST_DISMISS_MS);
      toastTimersRef.current.add(timer);
    },
    [nextId],
  );

  const syncWorkspaceTree = useCallback(
    async (notifyOnError: boolean): Promise<void> => {
      try {
        setWorkspaceTree(await client.fetchWorkspaceTree());
      } catch (error: unknown) {
        if (notifyOnError) notify("Erro ao carregar arquivos", formatErrorMessage(error), "error");
      }
    },
    [client, notify],
  );

  const refreshWorkspaceTree = useCallback(async (): Promise<void> => {
    await syncWorkspaceTree(true);
  }, [syncWorkspaceTree]);

  useEffect(() => {
    const timers = toastTimersRef.current;
    return () => {
      streamAbortRef.current?.abort();
      for (const timer of timers) clearTimeout(timer);
      timers.clear();
    };
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { window.localStorage.setItem(THEME_STORAGE_KEY, theme); } catch { return; }
  }, [theme]);

  useEffect(() => {
    let active = true;
    void client.fetchState()
      .then((nextState) => { if (active) hydrateState(nextState); })
      .catch((error: unknown) => {
        if (active) notify("Erro ao sincronizar estado", formatErrorMessage(error), "error");
      });
    void client.fetchWorkspaceTree()
      .then((tree) => { if (active) setWorkspaceTree(tree); })
      .catch(() => undefined);
    return () => { active = false; };
  }, [client, hydrateState, notify]);

  const updateTheme = useCallback(
    async (nextTheme: WebTheme): Promise<void> => {
      const previousTheme = theme;
      setTheme(nextTheme);
      try {
        const result = await client.updateTheme(nextTheme);
        setTheme(result.theme);
        setHarnessState((prev) => (prev ? { ...prev, theme: result.theme } : prev));
        notify("Tema atualizado", `Tema "${result.theme}" aplicado.`, "info");
      } catch (error: unknown) {
        setTheme(previousTheme);
        notify("Erro ao salvar tema", formatErrorMessage(error), "error");
      }
    },
    [client, notify, theme],
  );

  const stopStreaming = useCallback((): void => {
    const controller = streamAbortRef.current;
    if (controller && !controller.signal.aborted) {
      controller.abort();
    }
  }, []);

  const sendMessage = useCallback(
    async (rawMessage: string): Promise<void> => {
      const message = rawMessage.trim();
      if (!message || streamingRef.current || stateRef.current?.pendingApproval) return;

      const themeMatch = message.match(/^\/theme\s+([a-z0-9_-]+)$/i);
      if (themeMatch?.[1]) {
        const candidate = themeMatch[1].toLowerCase();
        if (isWebTheme(candidate)) await updateTheme(candidate);
        else notify("Tema inválido", `Use: ${WEB_THEMES.join(", ")}`, "warning");
        return;
      }

      const initialHistoryLength = stateRef.current?.session.history.length ?? 0;
      const controller = new AbortController();
      streamAbortRef.current = controller;
      let syncedFromDone = false;
      let hadError = false;
      let aborted = false;

      setIsStreaming(true);
      streamingRef.current = true;
      setLiveTurn({
        id: nextId("turn"),
        userPrompt: message,
        agentName: DEFAULT_AGENT_NAME,
        thinkingLabel: "Pensando…",
        segments: [],
        footer: null,
      });

      const handleEvent = (event: SseEvent): void => {
        if (event.kind === "approval_required") {
          setHarnessState((prev) =>
            prev ? { ...prev, phase: "awaiting_approval", pendingApproval: event.approval } : prev,
          );
        } else if (event.kind === "approval_resolved") {
          setHarnessState((prev) => applyResolvedApprovalState(prev, event.action, event.approvalId));
        } else if (event.kind === "error") {
          hadError = true;
          const detail = event.rollbackMessage ? `${event.message} (${event.rollbackMessage})` : event.message;
          notify("Erro na execução", detail, "error");
        } else if (event.kind === "done") {
          syncedFromDone = true;
          const clearTurn = event.state.session.history.length > initialHistoryLength || !hadError;
          hydrateState(event.state, clearTurn);
          if (clearTurn) return;
        }
        setLiveTurn((prev) => (prev ? applyStreamEventToTurn(prev, event, () => nextId("seg")) : prev));
      };

      try {
        await client.streamChat(message, handleEvent, controller.signal);
      } catch (error: unknown) {
        if (isAbortError(error, controller.signal)) {
          aborted = true;
          setLiveTurn(null);
          notify("Execução interrompida", "O turno foi cancelado pelo usuário.", "warning");
        } else {
          const errorMsg = formatErrorMessage(error);
          setLiveTurn((prev) =>
            prev
              ? {
                  ...prev,
                  thinkingLabel: null,
                  segments: [...prev.segments, { kind: "error", id: nextId("seg"), message: errorMsg }],
                }
              : prev,
          );
          notify("Falha na conexão", errorMsg, "error");
        }
      } finally {
        if (streamAbortRef.current === controller) streamAbortRef.current = null;
        setIsStreaming(false);
        streamingRef.current = false;
        setHarnessState((prev) => (prev ? { ...prev, pendingApproval: null, phase: "idle" } : prev));
        if (!syncedFromDone) {
          try {
            hydrateState(await client.fetchState(), aborted);
          } catch (error: unknown) {
            notify("Erro ao sincronizar estado", formatErrorMessage(error), "error");
          }
        }
        await syncWorkspaceTree(false);
      }
    },
    [client, hydrateState, nextId, notify, syncWorkspaceTree, updateTheme],
  );

  const runNotified = useCallback(
    async (errorTitle: string, action: () => Promise<void>): Promise<void> => {
      try {
        await action();
      } catch (error: unknown) {
        notify(errorTitle, formatErrorMessage(error), "error");
      }
    },
    [notify],
  );

  const submitApproval = useCallback(
    async (action: ApprovalAction, reason?: string): Promise<void> => {
      const pending = stateRef.current?.pendingApproval;
      if (!pending || submittingApproval) return;
      setSubmittingApproval(true);
      try {
        await runNotified("Erro ao enviar decisão", async () => {
          await client.submitApproval(pending.approvalId, action, reason);
          setHarnessState((prev) => applyResolvedApprovalState(prev, action));
        });
      } finally {
        setSubmittingApproval(false);
      }
    },
    [client, runNotified, submittingApproval],
  );

  const createNewSession = useCallback(async (): Promise<void> => {
    if (streamingRef.current) return;
    await runNotified("Erro ao criar sessão", async () => {
      const nextState = await client.createNewSession();
      hydrateState(nextState, true);
      notify("Nova sessão criada", nextState.session.sessionId || "Sessão pronta.", "success");
    });
  }, [client, hydrateState, notify, runNotified]);

  const selectSession = useCallback(
    async (sessionId: string): Promise<void> => {
      if (!sessionId || streamingRef.current) return;
      await runNotified("Erro ao trocar sessão", async () => {
        hydrateState(await client.selectSession(sessionId), true);
      });
    },
    [client, hydrateState, runNotified],
  );

  const toggleAutoApprove = useCallback(async (): Promise<void> => {
    const nextEnabled = !(stateRef.current?.permissions.autoApprove ?? false);
    await runNotified("Erro ao alterar auto-approve", async () => {
      const nextState = await client.updateAutoApprove(nextEnabled);
      setHarnessState(nextState);
      const isAuto = nextState.permissions.autoApprove;
      notify(
        "Auto-approve atualizado",
        isAuto ? "Aprovação automática ativada na sessão." : "Confirmação humana (HitL) reativada.",
        isAuto ? "warning" : "info",
      );
    });
  }, [client, notify, runNotified]);

  const applyProvider = useCallback(
    async (provider: string, model: string): Promise<void> => {
      if (streamingRef.current) return;
      const cleanedProvider = provider.trim();
      const cleanedModel = model.trim();
      setProviderFeedback(null);
      try {
        const nextState = await client.updateProvider(
          cleanedProvider,
          cleanedModel.length > 0 ? cleanedModel : null,
        );
        setHarnessState(nextState);
        const label = [nextState.provider.name || cleanedProvider, nextState.provider.model || cleanedModel]
          .filter(Boolean)
          .join(" · ");
        setProviderFeedback({ message: `✓ Ativo: ${label}`, kind: "ok" });
        notify("Provedor atualizado", label, "success");
      } catch (error: unknown) {
        const errorMsg = formatErrorMessage(error);
        setProviderFeedback({ message: `✕ ${errorMsg}`, kind: "error" });
        notify("Erro ao trocar provedor", errorMsg, "error");
      }
    },
    [client, notify],
  );

  const switchWorkspace = useCallback(
    async (workspacePath: string): Promise<void> => {
      const cleaned = workspacePath.trim();
      if (!cleaned || streamingRef.current) return;
      await runNotified("Erro ao trocar workspace", async () => {
        const nextState = await client.updateWorkspace(cleaned);
        hydrateState(nextState, true);
        await syncWorkspaceTree(false);
        notify("Workspace atualizado", nextState.workspace, "success");
      });
    },
    [client, hydrateState, notify, runNotified, syncWorkspaceTree],
  );

  const executeUndo = useCallback(async (): Promise<void> => {
    if (streamingRef.current) return;
    await runNotified("Erro no rollback", async () => {
      const result = await client.executeUndo();
      setHarnessState(result.state);
      await syncWorkspaceTree(false);
      notify(
        result.ok ? "Rollback concluído" : "Rollback não aplicado",
        formatUndoDetail(result),
        result.ok ? "success" : "warning",
      );
    });
  }, [client, notify, runNotified, syncWorkspaceTree]);

  return {
    harnessState, workspaceTree, pipeline, theme, liveTurn, isStreaming, submittingApproval,
    providerFeedback, toasts, sendMessage, stopStreaming, submitApproval, createNewSession,
    selectSession, updateTheme, toggleAutoApprove, applyProvider, switchWorkspace,
    refreshWorkspaceTree, executeUndo, notify,
  };
}
