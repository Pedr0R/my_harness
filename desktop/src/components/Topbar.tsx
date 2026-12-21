import { Fragment, useEffect, useRef, useState } from "react";
import type { ReactElement } from "react";
import {
  GUARDRAIL_KEYS,
  PIPELINE_STAGES,
  type ExecutionPipelineState,
  type GuardrailsSummary,
  type PipelineStageKey,
  type RunPhase,
  type SessionMetrics,
} from "../models/harnessTypes";
import { formatCostLimitUsd, formatCostUsd } from "../services/diffFormatter";
import { RigMascot } from "./RigMascot";

export interface TopbarProps {
  readonly version: string;
  readonly workspace: string;
  readonly phase: RunPhase;
  readonly pipeline: ExecutionPipelineState;
  readonly metrics: SessionMetrics;
  readonly guardrails: GuardrailsSummary;
  readonly autoApprove: boolean;
  readonly isBusy: boolean;
  readonly isDesktop: boolean;
  readonly onOpenSidebar: () => void;
  readonly onToggleAutoApprove: () => Promise<void>;
  readonly onSwitchWorkspace: (workspace: string) => Promise<void>;
}

function formatStageLabel(stage: PipelineStageKey, activeToolName: string | null): string {
  switch (stage) {
    case "prompt":
      return "User: Prompt";
    case "thought":
      return "Thought";
    case "tool":
      return activeToolName ? `⚡ Tool: ${activeToolName}` : "⚡ Tool";
    case "verification":
      return "Verification";
    case "completed":
      return "Completed";
    default: {
      const _exhaustive: never = stage;
      return _exhaustive;
    }
  }
}

function phaseStatusInfo(phase: RunPhase): {
  readonly label: string;
  readonly glyph: string;
  readonly dotClass: string;
} {
  switch (phase) {
    case "idle":
      return { label: "IDLE", glyph: "●", dotClass: "phase-glyph phase-glyph--idle" };
    case "streaming":
      return { label: "RUNNING", glyph: "●", dotClass: "phase-glyph phase-glyph--running" };
    case "awaiting_approval":
      return { label: "APPROVAL", glyph: "▲", dotClass: "phase-glyph phase-glyph--approval" };
    default: {
      const _exhaustive: never = phase;
      return _exhaustive;
    }
  }
}

export function Topbar({
  version, workspace, phase, pipeline, metrics, guardrails,
  autoApprove, isBusy, isDesktop, onOpenSidebar, onToggleAutoApprove, onSwitchWorkspace,
}: TopbarProps): ReactElement {
  const [guardrailsOpen, setGuardrailsOpen] = useState(false);
  const [togglingAutoApprove, setTogglingAutoApprove] = useState(false);
  const [pickingWorkspace, setPickingWorkspace] = useState(false);
  const guardrailsAnchorRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    function handleDocumentClick(event: MouseEvent): void {
      if (!(event.target instanceof Node)) return;
      if (guardrailsOpen && !guardrailsAnchorRef.current?.contains(event.target)) {
        setGuardrailsOpen(false);
      }
    }
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") setGuardrailsOpen(false);
    }
    document.addEventListener("click", handleDocumentClick);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("click", handleDocumentClick);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [guardrailsOpen]);

  const versionLabel = version.startsWith("v") ? version : `v${version}`;
  const workspaceLabel = workspace || "Carregando workspace…";
  const costText = metrics.maxCost > 0
    ? `${formatCostUsd(metrics.cost)} / ${formatCostLimitUsd(metrics.maxCost)}`
    : formatCostUsd(metrics.cost);
  const turnsText = metrics.maxTurns > 0 ? `${metrics.nTurns}/${metrics.maxTurns}` : `${metrics.nTurns}`;
  const guardrailsLabel = `${guardrails.active}/${guardrails.total} ativos`;
  const allGuardrailsActive = guardrails.active === guardrails.total;
  const activeStageIndex = PIPELINE_STAGES.indexOf(pipeline.activeStage);
  const phaseInfo = phaseStatusInfo(phase);

  async function handleToggleAutoApprove(): Promise<void> {
    if (togglingAutoApprove) return;
    setTogglingAutoApprove(true);
    try { await onToggleAutoApprove(); } finally { setTogglingAutoApprove(false); }
  }

  async function handlePickWorkspace(): Promise<void> {
    const bridge = window.myhnsDesktop;
    if (!bridge || pickingWorkspace || isBusy) return;
    setPickingWorkspace(true);
    try {
      const folder = await bridge.selectWorkspaceFolder();
      if (folder) await onSwitchWorkspace(folder);
    } finally {
      setPickingWorkspace(false);
    }
  }

  return (
    <header className="topbar" aria-label="Cabeçalho global do workbench">
      <div className="topbar-left">
        <button id="sidebar-toggle-btn" className="icon-btn sidebar-toggle-btn" type="button" aria-label="Abrir barra lateral" data-testid="sidebar-toggle" onClick={onOpenSidebar}>
          ☰
        </button>

        <RigMascot variant="header" />

        <div className="topbar-brand-copy">
          <div className="topbar-brand-row">
            <span className="topbar-brand-title">my-harness</span>
            <span id="version-badge" className="topbar-brand-sub mono">{versionLabel} · AGENT HARNESS</span>
            {isDesktop ? <span className="desktop-badge" data-testid="desktop-badge">Desktop</span> : null}
          </div>
          <div className="topbar-workspace-row" id="workspace-pill" title={workspaceLabel}>
            <span id="workspace-path" className="topbar-workspace-path mono">{workspaceLabel}</span>
            {isDesktop ? (
              <button type="button" className="workspace-pick-btn" data-testid="workspace-pick-btn" disabled={isBusy || pickingWorkspace} title="Selecionar pasta do workspace" onClick={() => { void handlePickWorkspace(); }}>
                Trocar
              </button>
            ) : null}
          </div>
        </div>
      </div>

      <nav className="pipeline-stepper" aria-label="Pipeline de execução">
        {PIPELINE_STAGES.map((stage, index) => {
          const isActive = stage === pipeline.activeStage;
          const isDone = !isActive && (index < activeStageIndex || pipeline.activeStage === "completed");
          const nodeClass = `pipeline-node${isActive ? " is-active" : isDone ? " is-done" : ""}`;
          return (
            <Fragment key={stage}>
              {index > 0 ? (
                <span className={`pipeline-arrow${index <= activeStageIndex ? " is-lit" : ""}`} aria-hidden="true">→</span>
              ) : null}
              <span className={nodeClass} aria-current={isActive ? "step" : undefined}>
                {formatStageLabel(stage, pipeline.activeToolName)}
              </span>
            </Fragment>
          );
        })}
      </nav>

      <div className="topbar-right">
        <span className="telemetry-pill mono" title="Custo acumulado na sessão">
          <span className="telemetry-pill-key">Cost:</span> {costText}
        </span>

        <span className="telemetry-pill mono" title="Turnos utilizados na sessão">
          <span className="telemetry-pill-key">Turns:</span> {turnsText}
        </span>

        <div className="popover-anchor" ref={guardrailsAnchorRef}>
          <button
            id="guardrails-pill" className="telemetry-pill telemetry-pill--interactive" type="button"
            aria-expanded={guardrailsOpen} data-testid="guardrails-pill" title="Ver detalhes dos guardrails"
            onClick={(event) => { event.stopPropagation(); setGuardrailsOpen((prev) => !prev); }}
          >
            <span className={`status-dot ${allGuardrailsActive ? "status-dot--ok" : "status-dot--warn"}`} aria-hidden="true" />
            <span id="guardrails-text">{guardrailsLabel}</span>
          </button>

          <div id="guardrails-popover" className="popover" role="region" aria-label="Detalhes dos guardrails" hidden={!guardrailsOpen}>
            <div className="popover-title">◈ Guardrails de segurança</div>
            <ul id="guardrails-list" className="guardrails-list">
              {GUARDRAIL_KEYS.map((key) => {
                const isOn = guardrails.details[key];
                return (
                  <li key={key} className="guardrail-item">
                    <span className="guardrail-name">{key}</span>
                    <span className={`guardrail-state ${isOn ? "is-on" : "is-off"}`}>{isOn ? "✓ ativo" : "✕ inativo"}</span>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>

        <button
          id="auto-approve-toggle" className={`status-toggle-pill${autoApprove ? " is-active" : ""}`}
          type="button" aria-pressed={autoApprove} disabled={togglingAutoApprove}
          data-testid="auto-approve-toggle" title="Alternar modo Auto-Approve / Interactive na sessão"
          onClick={() => { void handleToggleAutoApprove(); }}
        >
          <span className={phaseInfo.dotClass} aria-hidden="true">{phaseInfo.glyph}</span>
          <span className="status-toggle-phase mono">{phaseInfo.label}</span>
          <span className="status-toggle-mode">({autoApprove ? "Auto-Approve" : "Interactive"})</span>
        </button>
      </div>
    </header>
  );
}
