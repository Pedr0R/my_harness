import { useEffect, useRef, useState } from "react";
import type { ReactElement } from "react";
import {
  GUARDRAIL_KEYS,
  type CheckpointSummary,
  type GuardrailsSummary,
  type ProviderSummary,
} from "../models/harnessTypes";

export interface TopbarProps {
  readonly workspace: string;
  readonly provider: ProviderSummary;
  readonly checkpoint: CheckpointSummary;
  readonly guardrails: GuardrailsSummary;
  readonly autoApprove: boolean;
  readonly isBusy: boolean;
  readonly isDesktop: boolean;
  readonly undoPopoverOpen: boolean;
  readonly onUndoPopoverOpenChange: (open: boolean) => void;
  readonly onOpenSidebar: () => void;
  readonly onExecuteUndo: () => Promise<void>;
  readonly onToggleAutoApprove: () => Promise<void>;
  readonly onSwitchWorkspace: (workspace: string) => Promise<void>;
}

function checkpointDotClass(status: CheckpointSummary["status"]): string {
  switch (status) {
    case "ativo":
      return "status-dot status-dot--ok";
    case "desabilitado":
      return "status-dot status-dot--warn";
    case "indisponível":
      return "status-dot status-dot--error";
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

export function Topbar({
  workspace,
  provider,
  checkpoint,
  guardrails,
  autoApprove,
  isBusy,
  isDesktop,
  undoPopoverOpen,
  onUndoPopoverOpenChange,
  onOpenSidebar,
  onExecuteUndo,
  onToggleAutoApprove,
  onSwitchWorkspace,
}: TopbarProps): ReactElement {
  const [guardrailsOpen, setGuardrailsOpen] = useState(false);
  const [executingUndo, setExecutingUndo] = useState(false);
  const [togglingAutoApprove, setTogglingAutoApprove] = useState(false);
  const [pickingWorkspace, setPickingWorkspace] = useState(false);

  const undoAnchorRef = useRef<HTMLDivElement | null>(null);
  const guardrailsAnchorRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    function handleDocumentClick(event: MouseEvent): void {
      if (!(event.target instanceof Node)) return;
      if (undoPopoverOpen && !undoAnchorRef.current?.contains(event.target)) {
        onUndoPopoverOpenChange(false);
      }
      if (guardrailsOpen && !guardrailsAnchorRef.current?.contains(event.target)) {
        setGuardrailsOpen(false);
      }
    }
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        onUndoPopoverOpenChange(false);
        setGuardrailsOpen(false);
      }
    }
    document.addEventListener("click", handleDocumentClick);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("click", handleDocumentClick);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [guardrailsOpen, onUndoPopoverOpenChange, undoPopoverOpen]);

  const workspaceLabel = workspace || "—";
  const providerModelLabel = [provider.name, provider.model].filter(Boolean).join(" · ") || "—";
  const undoSuffix = checkpoint.availableUndos > 0 ? ` (${checkpoint.availableUndos})` : "";
  const checkpointText = `Git: ${checkpoint.status}${undoSuffix}`;
  const guardrailsLabel = `${guardrails.active}/${guardrails.total} ativos`;
  const allGuardrailsActive = guardrails.active === guardrails.total;

  async function handleConfirmUndo(): Promise<void> {
    if (executingUndo) return;
    setExecutingUndo(true);
    try {
      await onExecuteUndo();
      onUndoPopoverOpenChange(false);
    } finally {
      setExecutingUndo(false);
    }
  }

  async function handleToggleAutoApprove(): Promise<void> {
    if (togglingAutoApprove) return;
    setTogglingAutoApprove(true);
    try {
      await onToggleAutoApprove();
    } finally {
      setTogglingAutoApprove(false);
    }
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
    <header className="topbar" aria-label="Barra de contexto e estado">
      <div className="topbar-left">
        <button id="sidebar-toggle-btn" className="icon-btn sidebar-toggle-btn" type="button" aria-label="Abrir barra lateral" data-testid="sidebar-toggle" onClick={onOpenSidebar}>
          ☰
        </button>

        <div className={`workspace-pill${isDesktop ? " workspace-pill--desktop" : ""}`} id="workspace-pill" title={workspaceLabel}>
          <span className="pill-dot" aria-hidden="true">◈</span>
          <span id="workspace-path" className="workspace-path mono">{workspaceLabel}</span>
          {isDesktop ? (
            <button type="button" className="workspace-pick-btn" data-testid="workspace-pick-btn" disabled={isBusy || pickingWorkspace} title="Selecionar pasta do workspace" onClick={() => { void handlePickWorkspace(); }}>
              Trocar
            </button>
          ) : null}
        </div>

        <div id="provider-model-pill" className="status-pill status-pill--brand mono" title="Provedor e modelo ativos">
          {providerModelLabel}
        </div>
      </div>

      <div className="topbar-right">
        <div className="popover-anchor" ref={undoAnchorRef}>
          <div className="checkpoint-group">
            <span id="checkpoint-pill" className="status-pill" data-testid="checkpoint-pill" title="Status do Git Checkpoint">
              <span className={checkpointDotClass(checkpoint.status)} aria-hidden="true" />
              <span id="checkpoint-text">{checkpointText}</span>
            </span>
            <button
              id="undo-btn"
              className="btn btn-ghost btn-sm"
              type="button"
              disabled={checkpoint.availableUndos <= 0 || isBusy}
              data-testid="undo-btn"
              title="Reverter última alteração do agente (/undo)"
              onClick={(event) => {
                event.stopPropagation();
                setGuardrailsOpen(false);
                onUndoPopoverOpenChange(!undoPopoverOpen);
              }}
            >
              ↶ Rollback
            </button>
          </div>

          <div id="undo-popover" className="popover popover--warning" role="dialog" aria-label="Confirmar rollback" hidden={!undoPopoverOpen}>
            <div className="popover-title">▲ Confirmar rollback (/undo)</div>
            <p className="popover-body">
              Reverter o workspace para o último Git checkpoint salvo? Arquivos modificados pelo agente serão restaurados.
            </p>
            <div className="popover-actions">
              <button id="undo-cancel-btn" className="btn btn-ghost btn-sm" type="button" data-testid="undo-cancel-btn" onClick={() => onUndoPopoverOpenChange(false)}>
                Cancelar
              </button>
              <button id="undo-confirm-btn" className="btn btn-warning btn-sm" type="button" disabled={executingUndo} data-testid="undo-confirm-btn" onClick={() => { void handleConfirmUndo(); }}>
                Confirmar rollback
              </button>
            </div>
          </div>
        </div>

        <div className="popover-anchor" ref={guardrailsAnchorRef}>
          <button
            id="guardrails-pill"
            className="status-pill status-pill--interactive"
            type="button"
            aria-expanded={guardrailsOpen}
            data-testid="guardrails-pill"
            title="Ver detalhes dos guardrails"
            onClick={(event) => {
              event.stopPropagation();
              onUndoPopoverOpenChange(false);
              setGuardrailsOpen((prev) => !prev);
            }}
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
                    <span className={`guardrail-state ${isOn ? "is-on" : "is-off"}`}>
                      {isOn ? "✓ ativo" : "✕ inativo"}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>

        <button id="auto-approve-toggle" className={`toggle-pill${autoApprove ? " is-active" : ""}`} type="button" aria-pressed={autoApprove} disabled={togglingAutoApprove} data-testid="auto-approve-toggle" title="Alternar aprovação automática de ferramentas na sessão" onClick={() => { void handleToggleAutoApprove(); }}>
          <span className="toggle-indicator" aria-hidden="true" />
          <span>auto-approve</span>
        </button>
      </div>
    </header>
  );
}
