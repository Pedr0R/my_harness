import { useEffect, useRef, useState } from "react";
import type { ReactElement } from "react";
import type {
  CheckpointSummary, GuardrailsSummary, HistoryEntry, ProviderSummary, SessionMetrics,
} from "./models/harnessTypes";
import { useHarnessSession } from "./state/useHarnessSession";
import { BottomStatusBar } from "./components/BottomStatusBar";
import { ChatTimeline } from "./components/ChatTimeline";
import { Composer } from "./components/Composer";
import { EmptyState } from "./components/EmptyState";
import { HitlBanner } from "./components/HitlBanner";
import { IconAlert, IconPanelRight, IconUndo } from "./components/Icons";
import { RightInspector } from "./components/RightInspector";
import { Sidebar } from "./components/Sidebar";
import { ToastStack } from "./components/ToastStack";
import { Topbar } from "./components/Topbar";

const DEFAULT_PROVIDER: ProviderSummary = { name: "", model: "", label: "-", availableProviders: ["gemini"] };
const DEFAULT_CHECKPOINT: CheckpointSummary = { status: "indisponível", availableUndos: 0, gitBranch: null };
const DEFAULT_GUARDRAILS: GuardrailsSummary = {
  active: 4, total: 4,
  details: { path_sandboxing: true, command_safety: true, secrets_redaction: true, loop_detection: true },
};
const DEFAULT_METRICS: SessionMetrics = { interactions: 0, nTurns: 0, maxTurns: 0, cost: 0, maxCost: 0 };

function checkpointDotClass(status: CheckpointSummary["status"]): string {
  switch (status) {
    case "ativo": return "status-dot status-dot--ok";
    case "desabilitado": return "status-dot status-dot--warn";
    case "indisponível": return "status-dot status-dot--error";
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

function findLatestUserPrompt(history: readonly HistoryEntry[], livePrompt: string | null): string {
  if (livePrompt && livePrompt.trim().length > 0) return livePrompt.trim();
  for (let i = history.length - 1; i >= 0; i -= 1) {
    const entry = history[i];
    if (entry && entry.speaker === "user" && entry.text.trim().length > 0) return entry.text.trim();
  }
  return "";
}

export function App(): ReactElement {
  const {
    harnessState, workspaceTree, pipeline, theme, liveTurn, isStreaming,
    submittingApproval, providerFeedback, toasts, sendMessage, stopStreaming,
    submitApproval, createNewSession, selectSession, updateTheme, toggleAutoApprove,
    applyProvider, switchWorkspace, refreshWorkspaceTree, executeUndo, notify,
  } = useHarnessSession();

  const [composerValue, setComposerValue] = useState("");
  const [composerFocusSignal, setComposerFocusSignal] = useState(0);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false);
  const [undoPopoverOpen, setUndoPopoverOpen] = useState(false);
  const [executingUndo, setExecutingUndo] = useState(false);
  const wasStreamingRef = useRef(false);
  const undoAnchorRef = useRef<HTMLDivElement | null>(null);
  const isDesktop = Boolean(window.myhnsDesktop?.isDesktop);

  useEffect(() => {
    if (wasStreamingRef.current && !isStreaming) setComposerFocusSignal((c) => c + 1);
    wasStreamingRef.current = isStreaming;
  }, [isStreaming]);

  useEffect(() => {
    function onDocClick(event: MouseEvent): void {
      if (!(event.target instanceof Node)) return;
      if (undoPopoverOpen && !undoAnchorRef.current?.contains(event.target)) setUndoPopoverOpen(false);
    }
    function onKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        setMobileSidebarOpen(false);
        setMobileInspectorOpen(false);
        setUndoPopoverOpen(false);
      }
    }
    document.addEventListener("click", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("click", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [undoPopoverOpen]);

  const version = harnessState?.version ?? "0.1.0";
  const workspace = harnessState?.workspace ?? "";
  const phase = harnessState?.phase ?? (isStreaming ? "streaming" : "idle");
  const provider = harnessState?.provider ?? DEFAULT_PROVIDER;
  const checkpoint = harnessState?.checkpoint ?? DEFAULT_CHECKPOINT;
  const guardrails = harnessState?.guardrails ?? DEFAULT_GUARDRAILS;
  const metrics = harnessState?.metrics ?? DEFAULT_METRICS;
  const tools = harnessState?.tools ?? [];
  const autoApprove = harnessState?.permissions.autoApprove ?? false;
  const pendingApproval = harnessState?.pendingApproval ?? null;
  const history = harnessState?.session.history ?? [];
  const activeSessionId = harnessState?.session.sessionId ?? "";
  const sessions = harnessState?.sessions ?? [];
  const isBusy = isStreaming || (harnessState !== null && harnessState.phase !== "idle");

  const latestPrompt = findLatestUserPrompt(history, liveTurn?.userPrompt ?? null);
  const undoSuffix = checkpoint.availableUndos > 0 ? ` (${checkpoint.availableUndos})` : "";
  const checkpointText = `Git: ${checkpoint.gitBranch || checkpoint.status}${undoSuffix}`;

  function handleRequestUndo(): void {
    if (checkpoint.availableUndos > 0) setUndoPopoverOpen(true);
    else notify("Rollback indisponível", "Não há checkpoints pendentes para reverter.", "warning");
  }

  async function handleConfirmUndo(): Promise<void> {
    if (executingUndo) return;
    setExecutingUndo(true);
    try { await executeUndo(); setUndoPopoverOpen(false); } finally { setExecutingUndo(false); }
  }

  function handleSelectStarterPrompt(prompt: string): void {
    setComposerValue(prompt);
    setComposerFocusSignal((c) => c + 1);
  }

  function handleInsertFilePath(relativePath: string): void {
    setComposerValue((prev) => {
      const trimmed = prev.trimEnd();
      return trimmed.length > 0 ? `${trimmed} ${relativePath} ` : `${relativePath} `;
    });
    setComposerFocusSignal((c) => c + 1);
    setMobileInspectorOpen(false);
  }

  async function handleCreateNewSession(): Promise<void> {
    await createNewSession();
    setMobileSidebarOpen(false);
  }

  async function handleSelectSession(sessionId: string): Promise<void> {
    await selectSession(sessionId);
    setMobileSidebarOpen(false);
  }

  return (
    <>
      <div className="app-shell">
        <Topbar
          version={version} workspace={workspace} pipeline={pipeline}
          isBusy={isBusy} isDesktop={isDesktop}
          onOpenSidebar={() => { setMobileInspectorOpen(false); setMobileSidebarOpen(true); }}
          onSwitchWorkspace={switchWorkspace}
        />

        <div className="workbench-body">
          <div
            id="sidebar-backdrop" className="sidebar-backdrop"
            hidden={!mobileSidebarOpen && !mobileInspectorOpen}
            onClick={() => { setMobileSidebarOpen(false); setMobileInspectorOpen(false); }}
          />

          <Sidebar
            isOpen={mobileSidebarOpen} isStreaming={isStreaming} activeSessionId={activeSessionId}
            sessions={sessions} metrics={metrics} checkpoint={checkpoint} provider={provider}
            providerFeedback={providerFeedback} theme={theme}
            onCloseMobile={() => setMobileSidebarOpen(false)}
            onCreateNewSession={handleCreateNewSession} onSelectSession={handleSelectSession}
            onApplyProvider={applyProvider} onUpdateTheme={updateTheme}
          />

          <div className="main-column">
            <div className="session-subheader" aria-label="Cabeçalho da sessão">
              <div className="session-subheader-left">
                <span className="session-subheader-id mono">Sessão #{activeSessionId || "nova"}</span>
                {latestPrompt ? (
                  <>
                    <span className="session-subheader-sep" aria-hidden="true">·</span>
                    <span className="session-subheader-prompt" title={latestPrompt}>{latestPrompt}</span>
                  </>
                ) : null}
              </div>

              <div className="session-subheader-right">
                <div className="popover-anchor" ref={undoAnchorRef}>
                  <div className="checkpoint-group">
                    <span id="checkpoint-pill" className="status-pill mono" data-testid="checkpoint-pill" title="Status do Git Checkpoint">
                      <span className={checkpointDotClass(checkpoint.status)} aria-hidden="true" />
                      <span id="checkpoint-text">{checkpointText}</span>
                    </span>
                    <button
                      id="undo-btn" className="btn btn-ghost btn-sm" type="button"
                      disabled={checkpoint.availableUndos <= 0 || isBusy} data-testid="undo-btn"
                      title="Reverter última alteração do agente (/undo)"
                      onClick={(event) => { event.stopPropagation(); setUndoPopoverOpen((p) => !p); }}
                    >
                      <IconUndo size={13} /><span>Rollback</span>
                    </button>
                  </div>

                  <div id="undo-popover" className="popover popover--warning" role="dialog" aria-label="Confirmar rollback" hidden={!undoPopoverOpen}>
                    <div className="popover-title"><IconAlert size={13} /><span>Confirmar rollback (/undo)</span></div>
                    <p className="popover-body">
                      Reverter o workspace para o último Git checkpoint salvo? Arquivos modificados pelo agente serão restaurados.
                    </p>
                    <div className="popover-actions">
                      <button id="undo-cancel-btn" className="btn btn-ghost btn-sm" type="button" data-testid="undo-cancel-btn" onClick={() => setUndoPopoverOpen(false)}>Cancelar</button>
                      <button id="undo-confirm-btn" className="btn btn-warning btn-sm" type="button" disabled={executingUndo} data-testid="undo-confirm-btn" onClick={() => { void handleConfirmUndo(); }}>Confirmar rollback</button>
                    </div>
                  </div>
                </div>

                <button
                  type="button" className="btn btn-ghost btn-sm inspector-toggle-btn"
                  aria-expanded={mobileInspectorOpen} title="Abrir inspetor de workspace e ferramentas"
                  onClick={() => { setMobileSidebarOpen(false); setMobileInspectorOpen((p) => !p); }}
                >
                  <IconPanelRight size={13} /><span>Inspetor</span>
                </button>
              </div>
            </div>

            <ChatTimeline
              history={history} liveTurn={liveTurn} hasPendingApproval={pendingApproval !== null} onNotify={notify}
              emptyState={
                <EmptyState version={version} workspace={workspace} guardrails={guardrails} provider={provider} onSelectStarterPrompt={handleSelectStarterPrompt} />
              }
            />

            <HitlBanner pendingApproval={pendingApproval} submitting={submittingApproval} onSubmitDecision={submitApproval} />

            <Composer
              value={composerValue} onChange={setComposerValue} isStreaming={isStreaming}
              hasPendingApproval={pendingApproval !== null} focusSignal={composerFocusSignal}
              onSendMessage={sendMessage} onStopStreaming={stopStreaming}
              onRequestUndo={handleRequestUndo} onUpdateTheme={updateTheme} onNotify={notify}
            />
          </div>

          <RightInspector
            isOpen={mobileInspectorOpen} workspaceTree={workspaceTree} tools={tools}
            activeToolName={pipeline.activeToolName} history={history} liveTurn={liveTurn}
            metrics={metrics} onCloseMobile={() => setMobileInspectorOpen(false)}
            onRefreshWorkspaceTree={refreshWorkspaceTree} onInsertFilePath={handleInsertFilePath}
          />
        </div>

        <BottomStatusBar
          phase={phase} metrics={metrics} guardrails={guardrails} provider={provider}
          workspace={workspace} autoApprove={autoApprove} onToggleAutoApprove={toggleAutoApprove}
        />
      </div>
      <ToastStack toasts={toasts} />
    </>
  );
}

export default App;
