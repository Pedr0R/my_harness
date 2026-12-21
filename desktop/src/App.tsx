import { useEffect, useRef, useState } from "react";
import type { ReactElement } from "react";
import type {
  CheckpointSummary,
  GuardrailsSummary,
  ProviderSummary,
  SessionMetrics,
} from "./models/harnessTypes";
import { useHarnessSession } from "./state/useHarnessSession";
import { ChatTimeline } from "./components/ChatTimeline";
import { Composer } from "./components/Composer";
import { EmptyState } from "./components/EmptyState";
import { HitlBanner } from "./components/HitlBanner";
import { Sidebar } from "./components/Sidebar";
import { ToastStack } from "./components/ToastStack";
import { Topbar } from "./components/Topbar";

const DEFAULT_PROVIDER: ProviderSummary = {
  name: "",
  model: "",
  label: "—",
  availableProviders: ["gemini"],
};

const DEFAULT_CHECKPOINT: CheckpointSummary = {
  status: "indisponível",
  availableUndos: 0,
};

const DEFAULT_GUARDRAILS: GuardrailsSummary = {
  active: 4,
  total: 4,
  details: {
    path_sandboxing: true,
    command_safety: true,
    secrets_redaction: true,
    loop_detection: true,
  },
};

const DEFAULT_METRICS: SessionMetrics = {
  interactions: 0,
  nTurns: 0,
  maxTurns: 0,
  cost: 0,
  maxCost: 0,
};

export function App(): ReactElement {
  const {
    harnessState,
    theme,
    liveTurn,
    isStreaming,
    submittingApproval,
    providerFeedback,
    toasts,
    sendMessage,
    submitApproval,
    createNewSession,
    selectSession,
    updateTheme,
    toggleAutoApprove,
    applyProvider,
    switchWorkspace,
    executeUndo,
    notify,
  } = useHarnessSession();

  const [composerValue, setComposerValue] = useState("");
  const [composerFocusSignal, setComposerFocusSignal] = useState(0);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [undoPopoverOpen, setUndoPopoverOpen] = useState(false);
  const wasStreamingRef = useRef(false);

  const isDesktop = Boolean(window.myhnsDesktop?.isDesktop);

  useEffect(() => {
    if (wasStreamingRef.current && !isStreaming) {
      setComposerFocusSignal((count) => count + 1);
    }
    wasStreamingRef.current = isStreaming;
  }, [isStreaming]);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        setMobileSidebarOpen(false);
      }
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, []);

  const version = harnessState?.version ?? "0.1.0";
  const workspace = harnessState?.workspace ?? "";
  const provider = harnessState?.provider ?? DEFAULT_PROVIDER;
  const checkpoint = harnessState?.checkpoint ?? DEFAULT_CHECKPOINT;
  const guardrails = harnessState?.guardrails ?? DEFAULT_GUARDRAILS;
  const metrics = harnessState?.metrics ?? DEFAULT_METRICS;
  const autoApprove = harnessState?.permissions.autoApprove ?? false;
  const pendingApproval = harnessState?.pendingApproval ?? null;
  const history = harnessState?.session.history ?? [];
  const activeSessionId = harnessState?.session.sessionId ?? "";
  const sessions = harnessState?.sessions ?? [];
  const isBusy = isStreaming || (harnessState !== null && harnessState.phase !== "idle");

  function handleRequestUndo(): void {
    if (checkpoint.availableUndos > 0) {
      setUndoPopoverOpen(true);
    } else {
      notify("Rollback indisponível", "Não há checkpoints pendentes para reverter.", "warning");
    }
  }

  function handleSelectStarterPrompt(prompt: string): void {
    setComposerValue(prompt);
    setComposerFocusSignal((count) => count + 1);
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
        <div
          id="sidebar-backdrop"
          className="sidebar-backdrop"
          hidden={!mobileSidebarOpen}
          onClick={() => setMobileSidebarOpen(false)}
        />

        <Sidebar
          version={version}
          isDesktop={isDesktop}
          isOpen={mobileSidebarOpen}
          isStreaming={isStreaming}
          activeSessionId={activeSessionId}
          sessions={sessions}
          metrics={metrics}
          provider={provider}
          providerFeedback={providerFeedback}
          theme={theme}
          onCloseMobile={() => setMobileSidebarOpen(false)}
          onCreateNewSession={handleCreateNewSession}
          onSelectSession={handleSelectSession}
          onApplyProvider={applyProvider}
          onUpdateTheme={updateTheme}
        />

        <div className="main-column">
          <Topbar
            workspace={workspace || "Carregando workspace…"}
            provider={provider}
            checkpoint={checkpoint}
            guardrails={guardrails}
            autoApprove={autoApprove}
            isBusy={isBusy}
            isDesktop={isDesktop}
            undoPopoverOpen={undoPopoverOpen}
            onUndoPopoverOpenChange={setUndoPopoverOpen}
            onOpenSidebar={() => setMobileSidebarOpen(true)}
            onExecuteUndo={executeUndo}
            onToggleAutoApprove={toggleAutoApprove}
            onSwitchWorkspace={switchWorkspace}
          />

          <ChatTimeline
            history={history}
            liveTurn={liveTurn}
            hasPendingApproval={pendingApproval !== null}
            onNotify={notify}
            emptyState={
              <EmptyState
                version={version}
                workspace={workspace}
                guardrails={guardrails}
                provider={provider}
                onSelectStarterPrompt={handleSelectStarterPrompt}
              />
            }
          />

          <HitlBanner
            pendingApproval={pendingApproval}
            submitting={submittingApproval}
            onSubmitDecision={submitApproval}
          />

          <Composer
            value={composerValue}
            onChange={setComposerValue}
            isStreaming={isStreaming}
            hasPendingApproval={pendingApproval !== null}
            focusSignal={composerFocusSignal}
            onSendMessage={sendMessage}
            onRequestUndo={handleRequestUndo}
            onUpdateTheme={updateTheme}
            onNotify={notify}
          />
        </div>
      </div>

      <ToastStack toasts={toasts} />
    </>
  );
}

export default App;
